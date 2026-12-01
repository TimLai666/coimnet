//go:build !amd64

package learning

// axpy32 adds a*x[j] to dst[j] for every j < len(dst); x is at least as long.
func axpy32(dst, x []float32, a float32) {
	x = x[:len(dst)]
	for j := range dst {
		dst[j] += a * x[j]
	}
}
