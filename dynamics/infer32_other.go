//go:build !amd64

package dynamics

const haveSSEStep = false

const sseConstants = 1

var sseTable [sseConstants][4]uint32

func stepSigmoidSSE(drive, v, y, bias, gain, gb, alpha *float32, k *[sseConstants][4]uint32, n, softsign int) int {
	panic("stepSigmoidSSE needs amd64")
}

func blockDot(w []float32, src []int32, row []float32) float32 { return blockDotGo(w, src, row) }

func tileDot(w []float32, src []int32, row []float32, out *[8]float32) { tileDotGo(w, src, row, out) }

func diagAdd(drive, in, w, row, tsum []float32) { diagAddGo(drive, in, w, row, tsum) }
