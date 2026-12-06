package learning

import (
	"cmp"
	"context"
	"fmt"
	"math"
	"slices"

	"github.com/TimLai666/coimnet/dynamics"
)

// FastPredictor is an opt-in float32 prediction path for a last-step network
// whose core is an undelayed gated continuous core (any gate) with the
// softsign or tanh activation and no chemistry. The encoder and readout are
// float32 loops with no tape (each sum in input order) and the core runs
// dynamics.Infer32. Its logits differ from Network.Predict by float32
// rounding and the core's approximations, so it is meant
// for latency measurement and deployment, not as the reference result.
//
// A FastPredictor reuses its buffers and is not safe for concurrent use; build
// one per goroutine.
type FastPredictor struct {
	inputSize, outputSize int
	inputNodes            []int
	readoutNodes          []int
	// encoder is [inputSize][width] and readout [len(readoutNodes)][outputSize],
	// row-major float32; Predict multiplies them with plain loops so a call
	// allocates only its result.
	encoder, readout     []float32
	width                int
	core                 *dynamics.Infer32
	enc, row, initial, h []float32
	// xs holds one input row (or the readout nodes' outputs) as float32 for
	// gemv32.
	xs []float32
}

// CompileFastPredict packs p for FastPredictor. It refuses networks that the
// float32 path does not reproduce: other cores, vector nodes, a readout of
// every step, delayed edges, chemistry, or another gate or activation.
func (n *Network) CompileFastPredict(p Parameters) (*FastPredictor, error) {
	return n.CompileFastPredictPruned(p, 0)
}

// CompileFastPredictPruned is CompileFastPredict with the fraction drop of
// core edges with the smallest effective |weight| left out (ties broken by
// edge order), so the core sums fewer edges per step. drop is in [0, 1); 0
// keeps every edge. A pruned predictor is a different model from p: its
// accuracy has to be measured, and CoreEdges reports how many edges it kept.
func (n *Network) CompileFastPredictPruned(p Parameters, drop float64) (*FastPredictor, error) {
	if !(drop >= 0 && drop < 1) {
		return nil, fmt.Errorf("prune fraction %v is not in [0, 1)", drop)
	}
	if n == nil {
		return nil, fmt.Errorf("nil network")
	}
	cpu, ok := n.core.(continuousCore)
	if !ok {
		return nil, fmt.Errorf("fast predict needs a continuous core")
	}
	if n.config.Dynamics.StateDimension > 1 {
		return nil, fmt.Errorf("fast predict needs scalar nodes")
	}
	if n.config.ReadoutEveryStep {
		return nil, fmt.Errorf("fast predict reads the last step only")
	}
	if len(p.ThetaRaw) != 0 {
		return nil, fmt.Errorf("theta_raw requires a LIF core")
	}
	core, err := n.coreParameters(p)
	if err != nil {
		return nil, err
	}
	if k := int(drop * float64(len(core.Core.Weights))); k > 0 {
		core.Core.Weights = pruneSmallest(core.Core.Weights, k)
	}
	f, err := cpu.model.CompileInfer32(core.Core)
	if err != nil {
		return nil, err
	}
	width := inputWidth(n.config)
	encoder, err := float32Matrix([]int{n.config.InputSize, width}, p.Encoder)
	if err != nil {
		return nil, fmt.Errorf("encoder: %w", err)
	}
	readout, err := float32Matrix([]int{len(n.config.ReadoutNodes), n.config.OutputSize}, p.Readout)
	if err != nil {
		return nil, fmt.Errorf("readout: %w", err)
	}
	nodes := f.Nodes()
	return &FastPredictor{
		inputSize: n.config.InputSize, outputSize: n.config.OutputSize,
		inputNodes: append([]int(nil), n.config.InputNodes...), readoutNodes: append([]int(nil), n.config.ReadoutNodes...),
		encoder: encoder, readout: readout, width: width, core: f,
		enc: make([]float32, width), row: make([]float32, nodes), initial: make([]float32, nodes), h: make([]float32, n.config.OutputSize),
		xs: make([]float32, max(n.config.InputSize, len(n.config.ReadoutNodes))),
	}, nil
}

// float32Matrix validates values against shape like tensor and returns them
// as float32.
func float32Matrix(shape []int, values []float64) ([]float32, error) {
	t, err := tensor(shape, values)
	if err != nil {
		return nil, err
	}
	return t.Float32Data()
}

// CoreEdges is the number of core edges the predictor sums per step.
func (fp *FastPredictor) CoreEdges() int { return fp.core.Edges() }

// pruneSmallest returns a copy of w with its k smallest-magnitude entries set
// to zero, ties going to the lower index.
func pruneSmallest(w []float64, k int) []float64 {
	order := make([]int, len(w))
	for i := range order {
		order[i] = i
	}
	slices.SortStableFunc(order, func(a, b int) int { return cmp.Compare(math.Abs(w[a]), math.Abs(w[b])) })
	out := append([]float64(nil), w...)
	for _, e := range order[:k] {
		out[e] = 0
	}
	return out
}

// Predict starts an independent episode at zero voltage and returns the
// last-step readout, like Network.Predict.
func (fp *FastPredictor) Predict(ctx context.Context, input [][]float64) ([]float64, error) {
	return fastPredict(fp, ctx, input)
}

// Predict32 is Predict for float32 input rows, which the float32 path reads
// without converting, so a caller can keep its inputs at half the memory.
// Given the same values it returns the same logits as Predict.
func (fp *FastPredictor) Predict32(ctx context.Context, input [][]float32) ([]float64, error) {
	return fastPredict(fp, ctx, input)
}

func fastPredict[T float32 | float64](fp *FastPredictor, ctx context.Context, input [][]T) ([]float64, error) {
	if ctx == nil {
		return nil, fmt.Errorf("nil context")
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if len(input) == 0 {
		return nil, fmt.Errorf("empty input sequence")
	}
	for t, r := range input {
		if len(r) != fp.inputSize {
			return nil, fmt.Errorf("input[%d] width %d, want %d", t, len(r), fp.inputSize)
		}
		for i, x := range r {
			if v := float64(x); !finite(v) || math.Abs(v) > math.MaxFloat32 {
				return nil, fmt.Errorf("input[%d][%d] cannot be represented as finite float32", t, i)
			}
		}
	}
	if err := fp.core.Reset(fp.initial); err != nil {
		return nil, err
	}
	width, enc := fp.width, fp.enc
	for t, r := range input {
		// enc = x_t · encoder, summed over the inputs in order.
		clear(enc)
		xs := fp.xs[:len(r)]
		for i, v := range r {
			xs[i] = float32(v)
		}
		gemv32(enc, fp.encoder, xs, width)
		in := enc
		if fp.inputNodes != nil {
			in = fp.row
			for i, id := range fp.inputNodes {
				in[id] = enc[i]
			}
		}
		if err := fp.core.Step(in); err != nil {
			return nil, fmt.Errorf("step %d: %w", t, err)
		}
		if t%8 == 7 {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
		}
	}
	y, out, h := fp.core.Output(), fp.outputSize, fp.h
	clear(h)
	ys := fp.xs[:len(fp.readoutNodes)]
	for r, id := range fp.readoutNodes {
		ys[r] = y[id]
	}
	gemv32(h, fp.readout, ys, out)
	logits := make([]float64, out)
	for i, v := range h {
		if !finite(float64(v)) {
			return nil, fmt.Errorf("non-finite prediction")
		}
		logits[i] = float64(v)
	}
	return logits, nil
}
