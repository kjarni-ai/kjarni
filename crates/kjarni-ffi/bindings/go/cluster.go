package kjarni

import (
	"fmt"
	"runtime"
	"unsafe"
)

// Cluster is one group of vectors: their indexes, in order, and the one that
// stands for the group, the member closest in direction to the group's mean.
type Cluster struct {
	Members        []int
	Representative int
}

// ClusterByDistance groups vectors by average-linkage clustering on cosine
// distance, scikit-learn's AgglomerativeClustering(metric="cosine",
// linkage="average"): clusters distance apart or more stay apart. A cosine
// distance is 0 for the same direction, 1 for unrelated and 2 for opposite.
// Clusters come largest first, ties by first member. No model is involved.
func ClusterByDistance(vectors [][]float32, distance float32) ([]Cluster, error) {
	if !(distance > 0) {
		return nil, &KjarniError{Code: ErrInvalidConfig, Message: fmt.Sprintf("the distance to stop at must be above 0; got %v", distance)}
	}
	return cluster(vectors, distance, 0)
}

// ClusterByCount is ClusterByDistance merging until count clusters are left.
func ClusterByCount(vectors [][]float32, count int) ([]Cluster, error) {
	if count < 1 {
		return nil, &KjarniError{Code: ErrInvalidConfig, Message: fmt.Sprintf("the number of clusters must be at least 1; got %d", count)}
	}
	return cluster(vectors, 0, count)
}

func cluster(vectors [][]float32, distance float32, count int) ([]Cluster, error) {
	if err := ensureInit(); err != nil {
		return nil, err
	}
	n := len(vectors)
	if n == 0 {
		return []Cluster{}, nil
	}
	dim := len(vectors[0])
	flat := make([]float32, 0, n*dim)
	for i, v := range vectors {
		if len(v) != dim {
			return nil, &KjarniError{Code: ErrInvalidConfig, Message: fmt.Sprintf("vector %d has %d values, expected %d", i, len(v), dim)}
		}
		flat = append(flat, v...)
	}
	if dim == 0 {
		flat = append(flat, 0)
	}
	labels := make([]uintptr, n)
	reps := make([]uintptr, n)
	var k uintptr

	// The message of a failed call is kept per OS thread.
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	code := _cluster(unsafe.Pointer(&flat[0]), uintptr(n), uintptr(dim), distance, uintptr(count),
		unsafe.Pointer(&labels[0]), unsafe.Pointer(&reps[0]), unsafe.Pointer(&k))
	runtime.KeepAlive(flat)
	if code != 0 {
		return nil, lastError(code)
	}

	out := make([]Cluster, k)
	for c := range out {
		out[c] = Cluster{Members: []int{}, Representative: int(reps[c])}
	}
	for i, l := range labels {
		out[l].Members = append(out[l].Members, i)
	}
	return out, nil
}
