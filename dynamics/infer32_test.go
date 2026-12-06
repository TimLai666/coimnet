package dynamics

import (
	"context"
	"math"
	"math/rand/v2"
	"strings"
	"testing"
)

type infer32Case struct {
	m       *Continuous
	p       Parameters
	inputs  [][]float64
	inputs3 [][]float32
}

func newInfer32Case(tb testing.TB, nodes, degree, steps int, shuffled bool) infer32Case {
	return newInfer32CaseWith(tb, nodes, degree, steps, shuffled, GateCurrentSoftsign, "softsign")
}

func newInfer32CaseWith(tb testing.TB, nodes, degree, steps int, shuffled bool, gate, activation string) infer32Case {
	rnd := rand.New(rand.NewPCG(1, 2))
	c := Config{Nodes: nodes, DT: 1, Activation: activation, Gate: gate}
	for target := range nodes {
		for range degree {
			c.Sources = append(c.Sources, rnd.IntN(nodes))
			c.Targets = append(c.Targets, target)
		}
	}
	if shuffled {
		rnd.Shuffle(len(c.Sources), func(i, j int) {
			c.Sources[i], c.Sources[j] = c.Sources[j], c.Sources[i]
			c.Targets[i], c.Targets[j] = c.Targets[j], c.Targets[i]
		})
	}
	m, err := NewContinuous(c)
	if err != nil {
		tb.Fatal(err)
	}
	p := Parameters{Weights: make([]float64, len(c.Sources)), Bias: make([]float64, nodes), LogTau: make([]float64, nodes), GateGain: make([]float64, nodes), GateBias: make([]float64, nodes)}
	for e := range p.Weights {
		p.Weights[e] = rnd.NormFloat64() * .2
	}
	for i := range nodes {
		p.Bias[i] = rnd.NormFloat64() * .1
		p.LogTau[i] = rnd.Float64() * 2
		p.GateGain[i] = rnd.NormFloat64()
		p.GateBias[i] = rnd.NormFloat64()
	}
	if gate == GateCurrentState {
		p.GateState = make([]float64, nodes)
		for i := range nodes {
			p.GateState[i] = rnd.NormFloat64()
		}
	}
	k := infer32Case{m: m, p: p, inputs: make([][]float64, steps), inputs3: make([][]float32, steps)}
	for t := range steps {
		k.inputs[t] = make([]float64, nodes)
		k.inputs3[t] = make([]float32, nodes)
		for i := range nodes {
			x := rnd.NormFloat64()
			k.inputs[t][i] = x
			k.inputs3[t][i] = float32(x)
		}
	}
	return k
}

func TestInfer32MatchesInfer(t *testing.T) {
	for _, shuffled := range []bool{false, true} {
		k := newInfer32Case(t, 300, 23, 28, shuffled)
		ctx := context.Background()
		want, err := k.m.InferLast(ctx, k.p, make([]float64, 300), k.inputs)
		if err != nil {
			t.Fatal(err)
		}
		f, err := k.m.CompileInfer32(k.p)
		if err != nil {
			t.Fatal(err)
		}
		got, err := f.InferLast(ctx, make([]float32, 300), k.inputs3)
		if err != nil {
			t.Fatal(err)
		}
		worst := 0.0
		for i := range want {
			worst = math.Max(worst, math.Abs(want[i]-float64(got[i])))
		}
		if worst > 1e-4 {
			t.Fatalf("shuffled=%v: max |float32 - float64| = %g, want <= 1e-4", shuffled, worst)
		}
	}
}

func TestInfer32MatchesInferForEveryGateAndActivation(t *testing.T) {
	ctx := context.Background()
	for _, gate := range []string{GateCurrentSoftsign, GateCurrent, GateCurrentState} {
		for _, act := range []string{"softsign", "tanh"} {
			k := newInfer32CaseWith(t, 200, 17, 40, true, gate, act)
			want, err := k.m.InferLast(ctx, k.p, make([]float64, 200), k.inputs)
			if err != nil {
				t.Fatal(err)
			}
			f, err := k.m.CompileInfer32(k.p)
			if err != nil {
				t.Fatalf("%s/%s: %v", gate, act, err)
			}
			got, err := f.InferLast(ctx, make([]float32, 200), k.inputs3)
			if err != nil {
				t.Fatal(err)
			}
			worst := 0.0
			for i := range want {
				worst = math.Max(worst, math.Abs(want[i]-float64(got[i])))
			}
			if worst > 1e-4 {
				t.Fatalf("%s/%s: max |float32 - float64| = %g, want <= 1e-4", gate, act, worst)
			}
		}
	}
}

func TestCompileInfer32Refuses(t *testing.T) {
	c := Config{Nodes: 2, DT: 1, Activation: "tanh", Sources: []int{0}, Targets: []int{1}}
	m, err := NewContinuous(c)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := m.CompileInfer32(Parameters{Weights: []float64{1}, Bias: make([]float64, 2), LogTau: make([]float64, 2)}); err == nil {
		t.Fatal("ungated tanh model compiled")
	}
}

func benchInferPair(b *testing.B, degree int) {
	k := newInfer32Case(b, 512, degree, 28, false)
	ctx := context.Background()
	b.Run("float64", func(b *testing.B) {
		init := make([]float64, 512)
		for b.Loop() {
			if _, err := k.m.InferLast(ctx, k.p, init, k.inputs); err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("float32", func(b *testing.B) {
		f, err := k.m.CompileInfer32(k.p)
		if err != nil {
			b.Fatal(err)
		}
		init := make([]float32, 512)
		b.ReportAllocs()
		for b.Loop() {
			if _, err := f.InferLast(ctx, init, k.inputs3); err != nil {
				b.Fatal(err)
			}
		}
	})
}

func BenchmarkInfer32K22(b *testing.B) { benchInferPair(b, 22) }
func BenchmarkInfer32K36(b *testing.B) { benchInferPair(b, 36) }

// BenchmarkInfer32Speech is the speech model's core shape: 416 nodes, 54
// in-edges each (about 22.5k with self-loops), the sigmoid gate, softsign and
// 28 steps.
func BenchmarkInfer32Speech(b *testing.B) {
	k := newInfer32CaseWith(b, 416, 54, 28, true, GateCurrent, "softsign")
	f, err := k.m.CompileInfer32(k.p)
	if err != nil {
		b.Fatal(err)
	}
	init := make([]float32, 416)
	ctx := context.Background()
	b.ReportAllocs()
	for b.Loop() {
		if _, err := f.InferLast(ctx, init, k.inputs3); err != nil {
			b.Fatal(err)
		}
	}
}

// TestFloat32TanhAndSigmoidAreAccurate pins the float32 approximations
// Infer32 uses against float64 math on a dense grid.
func TestFloat32TanhAndSigmoidAreAccurate(t *testing.T) {
	var worstTanh, worstSigmoid float64
	for x := -30.0; x <= 30; x += 3e-4 {
		v := float32(x)
		worstTanh = max(worstTanh, math.Abs(float64(tanh32(v))-math.Tanh(float64(v))))
		want := 1 / (1 + math.Exp(-float64(v)))
		worstSigmoid = max(worstSigmoid, math.Abs(float64(sigmoid32(v))-want)/want)
	}
	if worstTanh > 1e-6 || worstSigmoid > 1e-6 {
		t.Fatalf("worst tanh32 absolute error %.3g, worst sigmoid32 relative error %.3g; want both below 1e-6", worstTanh, worstSigmoid)
	}
	for _, v := range []float32{0, 1e-30, -1e-30, 1e-8} {
		if got := tanh32(v); math.Abs(float64(got-v)) > 1e-6*math.Abs(float64(v))+1e-38 {
			t.Fatalf("tanh32(%g) = %g", v, got)
		}
	}
	if s := sigmoid32(-200); s < 0 || s > 1e-37 {
		t.Fatalf("sigmoid32(-200) = %g", s)
	}
	if s := sigmoid32(200); s != 1 {
		t.Fatalf("sigmoid32(200) = %g", s)
	}
}

// newInfer32BlockCase wires every node from windows aligned windows of eight
// consecutive sources (as seqkmnist --wiring block8 does) plus extra single
// random edges, which may repeat or partly cover a window and must then stay
// single edges.
func newInfer32BlockCase(tb testing.TB, nodes, windows, extra, steps int) infer32Case {
	return newInfer32WindowCase(tb, nodes, windows, extra, steps, false)
}

// newInfer32WindowCase is newInfer32BlockCase whose aligned groups of eight
// nodes share their windows when tiles is set (seqkmnist --wiring tile8).
func newInfer32WindowCase(tb testing.TB, nodes, windows, extra, steps int, tiles bool) infer32Case {
	k := newInfer32CaseWith(tb, nodes, extra, steps, false, GateCurrent, "softsign")
	rnd := rand.New(rand.NewPCG(3, 4))
	c := k.m.config
	sources, targets := append([]int(nil), c.Sources...), append([]int(nil), c.Targets...)
	var shared []int
	for t := range nodes {
		if !tiles || t%8 == 0 {
			shared = rnd.Perm(nodes / 8)[:windows]
		}
		for _, w := range shared {
			for j := range 8 {
				sources, targets = append(sources, w*8+j), append(targets, t)
			}
		}
	}
	m, err := NewContinuous(Config{Nodes: nodes, DT: 1, Activation: c.Activation, Gate: c.Gate, Sources: sources, Targets: targets})
	if err != nil {
		tb.Fatal(err)
	}
	k.m = m
	for len(k.p.Weights) < len(sources) {
		k.p.Weights = append(k.p.Weights, rnd.NormFloat64()*.2)
	}
	return k
}

func TestInfer32BlocksMatchInfer(t *testing.T) {
	const nodes = 200
	k := newInfer32BlockCase(t, nodes, 5, 3, 30)
	ctx := context.Background()
	want, err := k.m.InferLast(ctx, k.p, make([]float64, nodes), k.inputs)
	if err != nil {
		t.Fatal(err)
	}
	f, err := k.m.CompileInfer32(k.p)
	if err != nil {
		t.Fatal(err)
	}
	// A window that also received a random single edge has nine edges and
	// stays unpacked, so a little fewer blocks than windows are expected.
	if f.Edges() != len(k.p.Weights) || len(f.bsrc) > 5*nodes || len(f.bsrc) < 4*nodes {
		t.Fatalf("Edges %d of %d, %d blocks for %d windows", f.Edges(), len(k.p.Weights), len(f.bsrc), 5*nodes)
	}
	got, err := f.InferLast(ctx, make([]float32, nodes), k.inputs3)
	if err != nil {
		t.Fatal(err)
	}
	worst := 0.0
	for i := range want {
		worst = math.Max(worst, math.Abs(want[i]-float64(got[i])))
	}
	if worst > 1e-4 {
		t.Fatalf("max |float32 - float64| = %g, want <= 1e-4", worst)
	}
}

func TestBlockDotMatchesGoExactly(t *testing.T) {
	rnd := rand.New(rand.NewPCG(5, 6))
	row := make([]float32, 64)
	for i := range row {
		row[i] = float32(rnd.NormFloat64())
	}
	for blocks := 1; blocks <= 9; blocks++ {
		w := make([]float32, 8*blocks)
		src := make([]int32, blocks)
		for i := range w {
			w[i] = float32(rnd.NormFloat64())
		}
		for i := range src {
			src[i] = int32(8 * rnd.IntN(8))
		}
		if got, want := blockDot(w, src, row), blockDotGo(w, src, row); math.Float32bits(got) != math.Float32bits(want) {
			t.Fatalf("%d blocks: %v, Go loop %v", blocks, got, want)
		}
	}
}

// BenchmarkInfer32SpeechBlock8 is the speech shape on the KWS features (49
// steps) with 7 aligned windows of 8 in-edges per node, against
// BenchmarkInfer32Speech49's 56 random in-edges.
func BenchmarkInfer32SpeechBlock8(b *testing.B) {
	benchInfer32(b, newInfer32BlockCase(b, 416, 7, 0, 49))
}

func BenchmarkInfer32Speech49(b *testing.B) {
	benchInfer32(b, newInfer32CaseWith(b, 416, 56, 49, true, GateCurrent, "softsign"))
}

func benchInfer32(b *testing.B, k infer32Case) {
	f, err := k.m.CompileInfer32(k.p)
	if err != nil {
		b.Fatal(err)
	}
	init := make([]float32, f.n)
	ctx := context.Background()
	b.ReportAllocs()
	for b.Loop() {
		if _, err := f.InferLast(ctx, init, k.inputs3); err != nil {
			b.Fatal(err)
		}
	}
}

func TestInfer32TilesMatchInfer(t *testing.T) {
	const nodes = 200
	k := newInfer32WindowCase(t, nodes, 5, 3, 30, true)
	ctx := context.Background()
	want, err := k.m.InferLast(ctx, k.p, make([]float64, nodes), k.inputs)
	if err != nil {
		t.Fatal(err)
	}
	f, err := k.m.CompileInfer32(k.p)
	if err != nil {
		t.Fatal(err)
	}
	// A window that one node of its group also receives as a random single
	// edge stays that node's single edges and the other nodes' blocks; with
	// 24 random edges per group about 40% of the windows remain tiles.
	if f.Edges() != len(k.p.Weights) || len(f.tsrc) > 5*nodes/8 || len(f.tsrc) < nodes/8 {
		t.Fatalf("Edges %d of %d, %d tiles for %d shared windows", f.Edges(), len(k.p.Weights), len(f.tsrc), 5*nodes/8)
	}
	got, err := f.InferLast(ctx, make([]float32, nodes), k.inputs3)
	if err != nil {
		t.Fatal(err)
	}
	worst := 0.0
	for i := range want {
		worst = math.Max(worst, math.Abs(want[i]-float64(got[i])))
	}
	if worst > 1e-4 {
		t.Fatalf("max |float32 - float64| = %g, want <= 1e-4", worst)
	}
}

func TestTileDotMatchesGoExactly(t *testing.T) {
	rnd := rand.New(rand.NewPCG(7, 8))
	row := make([]float32, 64)
	for i := range row {
		row[i] = float32(rnd.NormFloat64())
	}
	for tiles := 1; tiles <= 5; tiles++ {
		w := make([]float32, 64*tiles)
		src := make([]int32, tiles)
		for i := range w {
			w[i] = float32(rnd.NormFloat64())
		}
		for i := range src {
			src[i] = int32(8 * rnd.IntN(8))
		}
		var got, want [8]float32
		tileDot(w, src, row, &got)
		tileDotGo(w, src, row, &want)
		for i := range got {
			if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
				t.Fatalf("%d tiles, node %d: %v, Go loop %v", tiles, i, got[i], want[i])
			}
		}
	}
}

// newInfer32TileSelfCase is newInfer32WindowCase with shared windows only and
// a self-loop on every node that does not already read itself through its
// group's own window, as seqkmnist --wiring tile8 --self-loops builds it.
func newInfer32TileSelfCase(tb testing.TB, nodes, windows, steps int) infer32Case {
	k := newInfer32WindowCase(tb, nodes, windows, 0, steps, true)
	c := k.m.config
	sources, targets := append([]int(nil), c.Sources...), append([]int(nil), c.Targets...)
	has := map[[2]int]bool{}
	for e := range sources {
		has[[2]int{sources[e], targets[e]}] = true
	}
	for i := range nodes {
		if !has[[2]int{i, i}] {
			sources, targets = append(sources, i), append(targets, i)
		}
	}
	m, err := NewContinuous(Config{Nodes: nodes, DT: 1, Activation: c.Activation, Gate: c.Gate, Sources: sources, Targets: targets})
	if err != nil {
		tb.Fatal(err)
	}
	k.m = m
	rnd := rand.New(rand.NewPCG(13, 14))
	for len(k.p.Weights) < len(sources) {
		k.p.Weights = append(k.p.Weights, rnd.NormFloat64()*.2)
	}
	return k
}

func TestInfer32SelfLoopsBesideTilesMatchInfer(t *testing.T) {
	const nodes = 200
	k := newInfer32TileSelfCase(t, nodes, 5, 30)
	ctx := context.Background()
	want, err := k.m.InferLast(ctx, k.p, make([]float64, nodes), k.inputs)
	if err != nil {
		t.Fatal(err)
	}
	f, err := k.m.CompileInfer32(k.p)
	if err != nil {
		t.Fatal(err)
	}
	if !f.vector || len(f.tsrc) != 5*nodes/8 || f.Edges() != len(k.p.Weights) {
		t.Fatalf("vector %v, %d tiles of %d, Edges %d of %d", f.vector, len(f.tsrc), 5*nodes/8, f.Edges(), len(k.p.Weights))
	}
	got, err := f.InferLast(ctx, make([]float32, nodes), k.inputs3)
	if err != nil {
		t.Fatal(err)
	}
	worst := 0.0
	for i := range want {
		worst = math.Max(worst, math.Abs(want[i]-float64(got[i])))
	}
	if worst > 1e-4 {
		t.Fatalf("max |float32 - float64| = %g, want <= 1e-4", worst)
	}
}

func TestDiagAddMatchesGoExactly(t *testing.T) {
	rnd := rand.New(rand.NewPCG(15, 16))
	for n := range 19 {
		vec := func() []float32 {
			v := make([]float32, n)
			for i := range v {
				v[i] = float32(rnd.NormFloat64())
			}
			return v
		}
		in, w, row, tsum := vec(), vec(), vec(), vec()
		got, want := make([]float32, n), make([]float32, n)
		diagAdd(got, in, w, row, tsum)
		diagAddGo(want, in, w, row, tsum)
		for i := range got {
			if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
				t.Fatalf("n %d, node %d: %v, Go loop %v", n, i, got[i], want[i])
			}
		}
	}
}

// BenchmarkInfer32SpeechTile8Self is the kws5 shape: 416 nodes, six shared
// windows per group (in-degree 48) and a self-loop on every node.
func BenchmarkInfer32SpeechTile8Self(b *testing.B) {
	benchInfer32(b, newInfer32TileSelfCase(b, 416, 6, 49))
}

// BenchmarkInfer32SpeechTile8 is BenchmarkInfer32SpeechBlock8 with every
// aligned group of eight nodes sharing its windows.
func BenchmarkInfer32SpeechTile8(b *testing.B) {
	benchInfer32(b, newInfer32WindowCase(b, 416, 7, 0, 49, true))
}

func TestInfer32StepReportsTheFirstNonFiniteNeuron(t *testing.T) {
	const nodes = 64
	k := newInfer32TileSelfCase(t, nodes, 3, 2)
	for _, noSIMD := range []bool{false, true} {
		f, err := k.m.CompileInfer32(k.p)
		if err != nil {
			t.Fatal(err)
		}
		f.noSIMD = noSIMD
		f.bias[5], f.bias[9] = float32(math.Inf(1)), float32(math.Inf(1))
		if err := f.Reset(make([]float32, nodes)); err != nil {
			t.Fatal(err)
		}
		err = f.Step(k.inputs3[0])
		if err == nil || !strings.Contains(err.Error(), "neuron 5") {
			t.Fatalf("noSIMD %v: Step error %v, want neuron 5", noSIMD, err)
		}
	}
}
