package dynamics

import (
	"math"
	"testing"
)

// BenchmarkInfer32SpeechParts times one step's edge sum and its gate and
// activation update, with and without the SSE path, for both activations.
func BenchmarkInfer32SpeechParts(b *testing.B) {
	for _, act := range []string{"softsign", "tanh"} {
		k := newInfer32CaseWith(b, 416, 54, 28, true, GateCurrent, act)
		f, err := k.m.CompileInfer32(k.p)
		if err != nil {
			b.Fatal(err)
		}
		if err := f.Reset(make([]float32, 416)); err != nil {
			b.Fatal(err)
		}
		f.accumulate(k.inputs3[0])
		drive := append([]float32(nil), f.drive...)
		v0 := append([]float32(nil), f.v...)
		if act == "softsign" {
			b.Run("accumulate", func(b *testing.B) {
				for b.Loop() {
					f.accumulate(k.inputs3[0])
				}
			})
		}
		for _, noSIMD := range []bool{false, true} {
			name := "step-" + act
			if noSIMD {
				name += "-go"
			}
			b.Run(name, func(b *testing.B) {
				f.noSIMD = noSIMD
				defer func() { f.noSIMD = false }()
				for b.Loop() {
					copy(f.drive, drive)
					copy(f.v, v0)
					f.stepSigmoid()
				}
			})
		}
	}
}

// TestSSEStepIsBitIdentical runs the sigmoid-gate step with and without the
// SSE path, for both activations, on drives that cover tiny, ordinary,
// clamped and huge values.
func TestSSEStepIsBitIdentical(t *testing.T) {
	if !haveSSEStep {
		t.Skip("no SSE path on this architecture")
	}
	for _, act := range []string{"softsign", "tanh"} {
		for _, n := range []int{4, 7, 417} {
			k := newInfer32CaseWith(t, n, 3, 1, true, GateCurrent, act)
			a, _ := k.m.CompileInfer32(k.p)
			b, _ := k.m.CompileInfer32(k.p)
			b.noSIMD = true
			scales := []float32{1e-30, 1e-4, .3, 1, 5, 40, 200, 1e30}
			for step := range 40 {
				drive := make([]float32, n)
				for i := range drive {
					drive[i] = float32(math.Sin(float64(i*7+step*13))) * scales[(i+step)%len(scales)]
				}
				copy(a.drive, drive)
				copy(b.drive, drive)
				ba, bb := a.stepSigmoid(), b.stepSigmoid()
				if ba != bb {
					t.Fatalf("%s n %d step %d: bad %d vs %d", act, n, step, ba, bb)
				}
				for i := range n {
					if math.Float32bits(a.v[i]) != math.Float32bits(b.v[i]) || math.Float32bits(a.y[i]) != math.Float32bits(b.y[i]) {
						t.Fatalf("%s n %d step %d node %d: SSE v %g y %g, Go v %g y %g", act, n, step, i, a.v[i], a.y[i], b.v[i], b.y[i])
					}
				}
			}
		}
	}
}
