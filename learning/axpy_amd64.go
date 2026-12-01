package learning

// axpySSE adds a*x[j] to dst[j] for j < n, four lanes at a time; n is a
// multiple of 4. Each element gets the same single multiply and add as the Go
// loop, so the result is bit-identical.
//
//go:noescape
func axpySSE(dst, x *float32, a float32, n int)

// axpy32 adds a*x[j] to dst[j] for every j < len(dst); x is at least as long.
func axpy32(dst, x []float32, a float32) {
	n := len(dst) &^ 3
	if n > 0 {
		_ = x[n-1]
		axpySSE(&dst[0], &x[0], a, n)
	}
	x = x[:len(dst)]
	for j := n; j < len(dst); j++ {
		dst[j] += a * x[j]
	}
}
