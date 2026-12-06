//go:build !amd64

package learning

// axpy32 adds a*x[j] to dst[j] for every j < len(dst); x is at least as long.
func axpy32(dst, x []float32, a float32) {
	x = x[:len(dst)]
	for j := range dst {
		dst[j] += a * x[j]
	}
}

// gemv32 adds x[i]*w[i*stride+j] to dst[j] for every i < len(x) and
// j < len(dst), in increasing i for each j.
func gemv32(dst, w, x []float32, stride int) {
	for i, a := range x {
		axpy32(dst, w[i*stride:i*stride+len(dst)], a)
	}
}
