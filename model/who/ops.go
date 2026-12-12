package who

import (
	"fmt"
)

// execNode runs one graph node and stores its outputs. The Who graphs are
// executed in dependency order (see topoSort), so every input is already
// present in the environment.
func (ex *executor) execNode(n *nodeSpec) error {
	switch n.Op {
	// --- constants and aliases ---
	case "Constant":
		return ex.opConstant(n)
	case "ConstantOfShape":
		return ex.opConstantOfShape(n)
	case "Identity":
		return ex.opIdentity(n)
	case "Shape":
		return ex.opShape(n)
	case "Cast":
		return ex.opCast(n)

	// --- shape manipulation ---
	case "Transpose":
		return ex.opTranspose(n)
	case "Reshape":
		return ex.opReshape(n)
	case "Squeeze":
		return ex.opSqueeze(n)
	case "Unsqueeze":
		return ex.opUnsqueeze(n)
	case "Slice":
		return ex.opSlice(n)
	case "Concat":
		return ex.opConcat(n)
	case "Split":
		return ex.opSplit(n)
	case "Expand":
		return ex.opExpand(n)
	case "Resize":
		return ex.opResize(n)

	// --- matmul ---
	case "MatMulNT":
		return ex.opMatMulNT(n)
	case "MatMul":
		return ex.opMatMul(n)

	// --- normalization and softmax ---
	case "LayerNormalization":
		return ex.opLayerNorm(n)
	case "Softmax":
		return ex.opSoftmax(n)

	// --- elementwise binary ---
	case "Add":
		return ex.opBinary(n, 0)
	case "Sub":
		return ex.opBinary(n, 1)
	case "Mul":
		return ex.opBinary(n, 2)
	case "Div":
		return ex.opBinary(n, 3)

	// --- elementwise unary ---
	case "Relu":
		return ex.opRelu(n)
	case "Sigmoid":
		return ex.opSigmoid(n)
	case "Erf":
		return ex.opErf(n)
	case "Sqrt":
		return ex.opSqrt(n)
	case "Sign":
		return ex.opSign(n)

	// --- comparison / select / reduce ---
	case "Mod":
		return ex.opMod(n)
	case "Clip":
		return ex.opClip(n)
	case "Equal":
		return ex.opEqual(n)
	case "Where":
		return ex.opWhere(n)
	case "ReduceMax":
		return ex.opReduceMax(n)

	// --- convolution ---
	case "Conv":
		return ex.opConv(n)

	default:
		return fmt.Errorf("who: unsupported op %q (node %q)", n.Op, n.Name)
	}
}

// in returns the value at input index i, or nil when the input is absent
// (empty name or beyond the input list). A present-but-undefined input is an
// error.
func (ex *executor) in(n *nodeSpec, i int) (*value, error) {
	if i >= len(n.Inputs) || n.Inputs[i] == "" {
		return nil, nil
	}
	v, ok := ex.vals[n.Inputs[i]]
	if !ok {
		return nil, fmt.Errorf("who: node %q (%s) input %q is undefined", n.Name, n.Op, n.Inputs[i])
	}
	return v, nil
}

// inAt returns the value at input index i, requiring it to be present.
func (ex *executor) inAt(n *nodeSpec, i int) (*value, error) {
	v, err := ex.in(n, i)
	if err != nil {
		return nil, err
	}
	if v == nil {
		return nil, fmt.Errorf("who: node %q (%s) requires input %d", n.Name, n.Op, i)
	}
	return v, nil
}

// set stores a single-output value.
func (ex *executor) set(n *nodeSpec, v *value) {
	if len(n.Outputs) != 1 {
		panic("who: set called for multi-output node " + n.Name)
	}
	ex.vals[n.Outputs[0]] = v
}

// --- attribute helpers (JSON numbers arrive as float64) ---

func attrInt(a map[string]interface{}, key string, def int) int {
	if a == nil {
		return def
	}
	v, ok := a[key]
	if !ok {
		return def
	}
	switch x := v.(type) {
	case float64:
		return int(x)
	case int:
		return x
	case int64:
		return int(x)
	}
	return def
}

func attrFloat(a map[string]interface{}, key string, def float64) float64 {
	if a == nil {
		return def
	}
	v, ok := a[key]
	if !ok {
		return def
	}
	switch x := v.(type) {
	case float64:
		return x
	case int:
		return float64(x)
	case int64:
		return float64(x)
	}
	return def
}

func attrString(a map[string]interface{}, key, def string) string {
	if a == nil {
		return def
	}
	if s, ok := a[key].(string); ok {
		return s
	}
	return def
}

// attrInts returns an integer attribute as []int, handling JSON's float64 and
// the converter's []interface{} / []int forms.
func attrInts(a map[string]interface{}, key string) []int {
	if a == nil {
		return nil
	}
	v, ok := a[key]
	if !ok {
		return nil
	}
	switch x := v.(type) {
	case []interface{}:
		out := make([]int, len(x))
		for i, e := range x {
			out[i] = attrInt(map[string]interface{}{"_": e}, "_", 0)
		}
		return out
	case []int:
		return x
	case []float64:
		out := make([]int, len(x))
		for i, e := range x {
			out[i] = int(e)
		}
		return out
	}
	return nil
}

// int64Input reads an integer tensor input (shape, axes, starts, ends, steps).
func int64Input(v *value, what string) ([]int64, error) {
	if v == nil {
		return nil, fmt.Errorf("who: missing %s input", what)
	}
	xs, err := v.toI64()
	if err != nil {
		return nil, fmt.Errorf("who: %s input: %w", what, err)
	}
	return xs, nil
}
