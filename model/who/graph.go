package who

import (
	"fmt"
	"os"
	"sort"
)

// executor runs one graph over a value environment. Values are immutable once
// produced: every op allocates a fresh output, so aliasing an input value into
// the environment (Identity) is safe.
type executor struct {
	g    *graphSpec
	vals map[string]*value
	// packed caches the prepacked NT-GEMM buffers for MatMulNT weights, keyed
	// by weight tensor name. nil entries mean "not worth packing".
	packed map[string][]float32
	// plans caches per-node MatMulNT dispatch decisions.
	plans map[string]*mmntPlan
}

// mmntPlan is the resolved dispatch for one MatMulNT node.
type mmntPlan struct {
	weightName string
	n, k       int
	packed     []float32 // nil when unpacked
}

// Run executes the graph with the given inputs (keyed by graph input name) and
// returns the graph outputs keyed by output name.
func (g *graphSpec) Run(inputs map[string]*value) (map[string]*value, error) {
	ex := &executor{
		g:      g,
		vals:   make(map[string]*value, len(g.tensors)+len(inputs)+len(g.Nodes)),
		packed: make(map[string][]float32),
		plans:  make(map[string]*mmntPlan),
	}
	for name, v := range g.tensors {
		ex.vals[name] = v
	}
	for name, v := range inputs {
		ex.vals[name] = v
	}
	order, err := g.topoSort()
	if err != nil {
		return nil, err
	}
	trace := os.Getenv("WHO_TRACE") != ""
	for _, idx := range order {
		n := &g.Nodes[idx]
		if err := ex.execNode(n); err != nil {
			return nil, err
		}
		if trace {
			shapes := ""
			for _, o := range n.Outputs {
				if v, ok := ex.vals[o]; ok {
					shapes += fmt.Sprintf("%s%v(n=%d)", o, v.shape, v.numel())
				}
			}
			fmt.Printf("TRACE %s %s -> %s\n", n.Op, n.Name, shapes)
		}
	}
	out := make(map[string]*value, len(g.Outputs))
	for _, o := range g.Outputs {
		v, ok := ex.vals[o.Name]
		if !ok {
			return nil, fmt.Errorf("who: graph output %q was never produced", o.Name)
		}
		out[o.Name] = v
	}
	return out, nil
}

// topoSort returns node indices in dependency order. The Who graphs are not
// stored topologically sorted, so the executor must reorder them. Ties are
// broken by original index for determinism.
func (g *graphSpec) topoSort() ([]int, error) {
	producedBy := make(map[string]int, len(g.Nodes))
	for i, n := range g.Nodes {
		for _, o := range n.Outputs {
			if _, dup := producedBy[o]; dup {
				return nil, fmt.Errorf("who: value %q produced by more than one node", o)
			}
			producedBy[o] = i
		}
	}
	inputSet := make(map[string]bool, len(g.Inputs))
	for _, in := range g.Inputs {
		inputSet[in.Name] = true
	}
	// succ[i] = nodes consuming an output of node i; indeg = unmet dependency count.
	succ := make([][]int, len(g.Nodes))
	indeg := make([]int, len(g.Nodes))
	for i, n := range g.Nodes {
		seen := map[int]bool{}
		for _, in := range n.Inputs {
			if in == "" {
				continue // optional input not provided
			}
			if _, isInit := g.tensors[in]; isInit {
				continue
			}
			if inputSet[in] {
				continue
			}
			pi, ok := producedBy[in]
			if !ok {
				return nil, fmt.Errorf("who: node %q (%s) input %q is undefined", n.Name, n.Op, in)
			}
			if !seen[pi] {
				seen[pi] = true
				indeg[i]++
				succ[pi] = append(succ[pi], i)
			}
		}
	}
	// Kahn's algorithm; always expand the smallest available index so the order
	// is deterministic regardless of map iteration.
	queue := make([]int, 0, len(g.Nodes))
	for i := range g.Nodes {
		if indeg[i] == 0 {
			queue = append(queue, i)
		}
	}
	sort.Ints(queue)
	order := make([]int, 0, len(g.Nodes))
	for len(queue) > 0 {
		minPos := 0
		for p := 1; p < len(queue); p++ {
			if queue[p] < queue[minPos] {
				minPos = p
			}
		}
		cur := queue[minPos]
		queue = append(queue[:minPos], queue[minPos+1:]...)
		order = append(order, cur)
		for _, s := range succ[cur] {
			indeg[s]--
			if indeg[s] == 0 {
				queue = append(queue, s)
			}
		}
		sort.Ints(queue)
	}
	if len(order) != len(g.Nodes) {
		return nil, fmt.Errorf("who: graph has a cycle (%d/%d nodes ordered)", len(order), len(g.Nodes))
	}
	return order, nil
}
