//go:build !linux

package main

import "fmt"

func processRSSBytes() (int64, error) {
	return 0, fmt.Errorf("process RSS unavailable on this platform")
}
