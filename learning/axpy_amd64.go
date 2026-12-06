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

// gemvSSE adds x[i]*w[i*stride+j] to dst[j] for i < rows and j < n, n a
// multiple of 4, keeping sixteen (then four) outputs in registers across all
// rows. Each output gets its products added in row order, one multiply and
// one add each, so the result is bit-identical to rows calls of axpy32.
//
//go:noescape
func gemvSSE(dst, w, x *float32, rows, n, stride int)

// gemv32 adds x[i]*w[i*stride+j] to dst[j] for every i < len(x) and
// j < len(dst), in increasing i for each j: the same sums as calling axpy32
// once per row.
func gemv32(dst, w, x []float32, stride int) {
	if len(x) == 0 || len(dst) == 0 {
		return
	}
	if len(dst) > stride || len(w) < (len(x)-1)*stride+len(dst) {
		panic("learning: gemv32 matrix too small")
	}
	n := len(dst) &^ 3
	if n > 0 {
		gemvSSE(&dst[0], &w[0], &x[0], len(x), n, stride)
	}
	for j := n; j < len(dst); j++ {
		for i, a := range x {
			dst[j] += a * w[i*stride+j]
		}
	}
}
