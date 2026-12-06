package learning

import (
	"context"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/TimLai666/coimnet/dynamics"
)

func fastPredictFixture(t *testing.T, inputNodes bool, signs bool) (*Network, Parameters, [][]float64) {
	t.Helper()
	return fastPredictFixtureGate(t, inputNodes, signs, dynamics.GateCurrentSoftsign)
}

func fastPredictFixtureGate(t *testing.T, inputNodes bool, signs bool, gate string) (*Network, Parameters, [][]float64) {
	t.Helper()
	const nodes, degree, inputs, outputs, steps = 64, 9, 7, 5, 12
	rnd := rand.New(rand.NewPCG(3, 4))
	c := Config{
		Dynamics:  dynamics.Config{Nodes: nodes, DT: 1, Activation: "softsign", Gate: gate},
		InputSize: inputs, OutputSize: outputs,
	}
	for target := range nodes {
		for _, src := range rnd.Perm(nodes)[:degree] {
			c.Dynamics.Sources = append(c.Dynamics.Sources, src)
			c.Dynamics.Targets = append(c.Dynamics.Targets, target)
		}
	}
	for i := nodes - 20; i < nodes; i++ {
		c.ReadoutNodes = append(c.ReadoutNodes, i)
	}
	width := nodes
	if inputNodes {
		c.InputNodes = []int{0, 3, 5, 8, 13, 21}
		width = len(c.InputNodes)
	}
	edges := len(c.Dynamics.Sources)
	if signs {
		c.EdgeSigns = make([]int8, edges)
		for e := range c.EdgeSigns {
			c.EdgeSigns[e] = int8(rnd.IntN(3) - 1)
		}
	}
	n, err := NewNetwork(c)
	if err != nil {
		t.Fatal(err)
	}
	p := Parameters{
		Core: dynamics.Parameters{Weights: make([]float64, edges), Bias: make([]float64, nodes), LogTau: make([]float64, nodes),
			GateGain: make([]float64, nodes), GateBias: make([]float64, nodes)},
		Encoder: make([]float64, inputs*width), Readout: make([]float64, len(c.ReadoutNodes)*outputs),
	}
	for e := range p.Core.Weights {
		p.Core.Weights[e] = rnd.NormFloat64() * .3
		if signs && c.EdgeSigns[e] != 0 {
			p.Core.Weights[e] = math.Log(math.Abs(p.Core.Weights[e]) + 1e-3)
		}
	}
	for i := range nodes {
		p.Core.Bias[i], p.Core.LogTau[i] = rnd.NormFloat64()*.1, rnd.Float64()*2
		p.Core.GateGain[i], p.Core.GateBias[i] = rnd.NormFloat64(), rnd.NormFloat64()
	}
	if gate == dynamics.GateCurrentState {
		p.Core.GateState = make([]float64, nodes)
		for i := range nodes {
			p.Core.GateState[i] = rnd.NormFloat64()
		}
	}
	for i := range p.Encoder {
		p.Encoder[i] = rnd.NormFloat64() * .4
	}
	for i := range p.Readout {
		p.Readout[i] = rnd.NormFloat64() * .3
	}
	x := make([][]float64, steps)
	for s := range x {
		x[s] = make([]float64, inputs)
		for i := range x[s] {
			x[s][i] = rnd.Float64()
		}
	}
	return n, p, x
}

func TestFastPredictMatchesPredict(t *testing.T) {
	ctx := context.Background()
	for _, tc := range []struct {
		name               string
		inputNodes, signed bool
		gate               string
	}{{"all-nodes", false, false, dynamics.GateCurrentSoftsign}, {"input-nodes", true, false, dynamics.GateCurrentSoftsign},
		{"edge-signs", true, true, dynamics.GateCurrentSoftsign}, {"state-gate", true, false, dynamics.GateCurrentState}} {
		t.Run(tc.name, func(t *testing.T) {
			n, p, x := fastPredictFixtureGate(t, tc.inputNodes, tc.signed, tc.gate)
			want, err := n.Predict(ctx, p, x)
			if err != nil {
				t.Fatal(err)
			}
			fp, err := n.CompileFastPredict(p)
			if err != nil {
				t.Fatal(err)
			}
			for range 2 { // the second call must not see the first one's state
				got, err := fp.Predict(ctx, x)
				if err != nil {
					t.Fatal(err)
				}
				for i := range want {
					if d := math.Abs(want[i] - got[i]); d > 1e-4 {
						t.Fatalf("logit %d: fast %g, Predict %g (|d| = %g)", i, got[i], want[i], d)
					}
				}
			}
		})
	}
}

func TestCompileFastPredictRefusesEveryStepReadout(t *testing.T) {
	n, p, _ := fastPredictFixture(t, true, false)
	c := n.Config()
	c.ReadoutEveryStep = true
	every, err := NewNetwork(c)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := every.CompileFastPredict(p); err == nil {
		t.Fatal("compiled a network that reads every step")
	}
}

func TestFastPredictPrunedMatchesPredictWithZeroedWeights(t *testing.T) {
	ctx := context.Background()
	n, p, x := fastPredictFixtureGate(t, true, false, dynamics.GateCurrent)
	edges := len(p.Core.Weights)
	full, err := n.CompileFastPredict(p)
	if err != nil {
		t.Fatal(err)
	}
	if full.CoreEdges() != edges {
		t.Fatalf("unpruned predictor sums %d edges, want %d", full.CoreEdges(), edges)
	}
	fp, err := n.CompileFastPredictPruned(p, .5)
	if err != nil {
		t.Fatal(err)
	}
	if want := edges - edges/2; fp.CoreEdges() != want {
		t.Fatalf("pruned predictor sums %d edges, want %d", fp.CoreEdges(), want)
	}
	zeroed := p
	zeroed.Core.Weights = pruneSmallest(p.Core.Weights, edges/2)
	want, err := n.Predict(ctx, zeroed, x)
	if err != nil {
		t.Fatal(err)
	}
	got, err := fp.Predict(ctx, x)
	if err != nil {
		t.Fatal(err)
	}
	for i := range want {
		if d := math.Abs(want[i] - got[i]); d > 1e-4 {
			t.Fatalf("logit %d: pruned fast %g, Predict on zeroed weights %g", i, got[i], want[i])
		}
	}
	for _, drop := range []float64{-.1, 1, math.NaN()} {
		if _, err := n.CompileFastPredictPruned(p, drop); err == nil {
			t.Fatalf("accepted prune fraction %v", drop)
		}
	}
}

func TestPruneSmallestDropsTheSmallestMagnitudes(t *testing.T) {
	w := []float64{.3, -.1, .2, .1, -.5}
	got := pruneSmallest(w, 3)
	want := []float64{.3, 0, 0, 0, -.5}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("pruneSmallest = %v, want %v", got, want)
		}
	}
	if w[1] != -.1 {
		t.Fatal("pruneSmallest changed its input")
	}
}

// BenchmarkFastPredictSpeech is the speech recipe end to end: 28 inputs per
// step into 77 input nodes, 416 nodes with 54 in-edges, sigmoid gate,
// softsign, 339 readout nodes, 10 outputs, 28 steps.
// speechFastPredictCase is the speech model's shape (416 nodes, 54 random
// in-edges each, 28 inputs, 10 classes, 77 input nodes, the rest read out)
// with random parameters.
func speechFastPredictCase(tb testing.TB) (*Network, Parameters) {
	const nodes, degree, inputs, outputs, inputNodes = 416, 54, 28, 10, 77
	rnd := rand.New(rand.NewPCG(3, 4))
	c := Config{Dynamics: dynamics.Config{Nodes: nodes, DT: 1, Activation: "softsign", Gate: dynamics.GateCurrent}, InputSize: inputs, OutputSize: outputs}
	for target := range nodes {
		for _, src := range rnd.Perm(nodes)[:degree] {
			c.Dynamics.Sources = append(c.Dynamics.Sources, src)
			c.Dynamics.Targets = append(c.Dynamics.Targets, target)
		}
	}
	for i := range inputNodes {
		c.InputNodes = append(c.InputNodes, i)
	}
	for i := inputNodes; i < nodes; i++ {
		c.ReadoutNodes = append(c.ReadoutNodes, i)
	}
	n, err := NewNetwork(c)
	if err != nil {
		tb.Fatal(err)
	}
	e := len(c.Dynamics.Sources)
	p := Parameters{Core: dynamics.Parameters{Weights: make([]float64, e), Bias: make([]float64, nodes), LogTau: make([]float64, nodes), GateGain: make([]float64, nodes), GateBias: make([]float64, nodes)},
		Encoder: make([]float64, inputs*inputNodes), Readout: make([]float64, len(c.ReadoutNodes)*outputs)}
	for _, w := range [][]float64{p.Core.Weights, p.Encoder, p.Readout} {
		for i := range w {
			w[i] = rnd.NormFloat64() * .2
		}
	}
	return n, p
}

func BenchmarkFastPredictSpeech(b *testing.B) {
	const inputs, steps = 28, 28
	n, p := speechFastPredictCase(b)
	fp, err := n.CompileFastPredict(p)
	if err != nil {
		b.Fatal(err)
	}
	rnd := rand.New(rand.NewPCG(5, 6))
	x := make([][]float64, steps)
	for t := range x {
		x[t] = make([]float64, inputs)
		for i := range x[t] {
			x[t][i] = rnd.NormFloat64()
		}
	}
	ctx := context.Background()
	b.ReportAllocs()
	for b.Loop() {
		if _, err := fp.Predict(ctx, x); err != nil {
			b.Fatal(err)
		}
	}
}

func TestAxpy32MatchesGoLoopExactly(t *testing.T) {
	rnd := rand.New(rand.NewPCG(9, 10))
	for n := range 19 {
		dst, x := make([]float32, n), make([]float32, n+3)
		for i := range dst {
			dst[i] = float32(rnd.NormFloat64())
		}
		for i := range x {
			x[i] = float32(rnd.NormFloat64())
		}
		a := float32(rnd.NormFloat64())
		want := append([]float32(nil), dst...)
		for j := range want {
			want[j] += a * x[j]
		}
		axpy32(dst, x, a)
		for j := range dst {
			if math.Float32bits(dst[j]) != math.Float32bits(want[j]) {
				t.Fatalf("n %d, element %d: %v, Go loop %v", n, j, dst[j], want[j])
			}
		}
	}
}

func TestPredict32MatchesPredict(t *testing.T) {
	net, p := speechFastPredictCase(t)
	fp, err := net.CompileFastPredict(p)
	if err != nil {
		t.Fatal(err)
	}
	rnd := rand.New(rand.NewPCG(11, 12))
	in64 := make([][]float64, 5)
	in32 := make([][]float32, 5)
	for s := range in64 {
		in64[s] = make([]float64, net.config.InputSize)
		in32[s] = make([]float32, net.config.InputSize)
		for i := range in64[s] {
			x := float32(rnd.NormFloat64())
			in64[s][i], in32[s][i] = float64(x), x
		}
	}
	ctx := context.Background()
	a, err := fp.Predict(ctx, in64)
	if err != nil {
		t.Fatal(err)
	}
	b, err := fp.Predict32(ctx, in32)
	if err != nil {
		t.Fatal(err)
	}
	for i := range a {
		if a[i] != b[i] {
			t.Fatalf("logit %d: Predict %v, Predict32 %v", i, a[i], b[i])
		}
	}
	if _, err := fp.Predict32(ctx, [][]float32{{float32(math.Inf(1))}}); err == nil {
		t.Fatal("Predict32 accepted a non-finite input of the wrong width")
	}
}

func TestGemv32MatchesAxpyRowsExactly(t *testing.T) {
	rnd := rand.New(rand.NewPCG(13, 14))
	for _, shape := range [][3]int{{1, 1, 1}, {3, 4, 4}, {5, 10, 10}, {80, 77, 77}, {7, 19, 23}, {208, 10, 10}, {2, 33, 40}} {
		rows, n, stride := shape[0], shape[1], shape[2]
		w, x := make([]float32, rows*stride), make([]float32, rows)
		for i := range w {
			w[i] = float32(rnd.NormFloat64())
		}
		for i := range x {
			x[i] = float32(rnd.NormFloat64())
		}
		got, want := make([]float32, n), make([]float32, n)
		for j := range got {
			got[j] = float32(rnd.NormFloat64())
			want[j] = got[j]
		}
		gemv32(got, w, x, stride)
		for i, a := range x {
			for j := range want {
				want[j] += a * w[i*stride+j]
			}
		}
		for j := range got {
			if math.Float32bits(got[j]) != math.Float32bits(want[j]) {
				t.Fatalf("shape %v, output %d: %v, Go loop %v", shape, j, got[j], want[j])
			}
		}
	}
}
