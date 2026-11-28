//go:build !amd64

package dynamics

const haveSSEStep = false

const sseConstants = 1

var sseTable [sseConstants][4]uint32

func stepSigmoidSSE(drive, v, y, bias, gain, gb, alpha *float32, k *[sseConstants][4]uint32, n, softsign int) {
	panic("stepSigmoidSSE needs amd64")
}
