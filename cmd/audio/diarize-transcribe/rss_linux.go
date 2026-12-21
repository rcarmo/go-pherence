//go:build linux

package main

import (
	"fmt"
	"os"
	"strconv"
	"strings"
)

// processRSSBytes returns Linux resident memory by reading /proc/self/statm.
// This includes anonymous pages, file-backed pages, and resident mmap pages.
func processRSSBytes() (int64, error) {
	data, err := os.ReadFile("/proc/self/statm")
	if err != nil {
		return 0, err
	}
	fields := strings.Fields(string(data))
	if len(fields) < 2 {
		return 0, fmt.Errorf("parse /proc/self/statm: %q", data)
	}
	pages, err := strconv.ParseInt(fields[1], 10, 64)
	if err != nil {
		return 0, fmt.Errorf("parse resident pages: %w", err)
	}
	return pages * int64(os.Getpagesize()), nil
}
