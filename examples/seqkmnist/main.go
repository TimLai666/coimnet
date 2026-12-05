// seqkmnist trains a sparse, wide continuous core on column-sequential KMNIST
// (EXAMPLE ONLY): each image is read one column per step, 28 steps of 28
// pixels, and the class is read from the readout nodes after the last step.
// Every target node receives in-degree edges from uniformly drawn sources, so
// the parameter count grows with edges rather than with nodes squared. With
// --store the edges come from a connectome subgraph store instead, and
// --rewire trains a same-size null model of them.
//
// It trains with softmax cross-entropy and minibatches (AccumulateSteps plus
// Trainer.StepBatch; with --gpu the core of each minibatch runs on the device
// through learning.NewGPUBatchTrainer), evaluates the official test split
// (and, with --val-count, a validation split held out of the training images,
// for choosing hyperparameters without the test split) and, with --bench,
// writes a bench.Result measured one image per call on one thread, so it can be
// compared with scripts/research/seqlab.py on the same machine.
//
// With --seq it reads scripts/kws/prepare.py's feature sequences instead
// (standard Speech Commands keyword spotting: 98 frames of 40 log-mel
// bands, 12 classes), scores valid.seq as the validation split and the
// official test set as the test split, so it races scripts/kws/baselines.py
// on the same inputs.
package main

import (
	"bufio"
	"compress/gzip"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"runtime"
	"runtime/pprof"
	"strconv"
	"strings"
	"time"

	"github.com/TimLai666/coimnet/bench"
	"github.com/TimLai666/coimnet/dynamics"
	"github.com/TimLai666/coimnet/learning"
)

const (
	side    = 28
	classes = 10
)

type settings struct {
	DataDir      string  `json:"-"`
	Nodes        int     `json:"nodes"`
	InputNodes   int     `json:"input_nodes"`
	ReadoutNodes int     `json:"readout_nodes"`
	InDegree     int     `json:"in_degree"`
	Epochs       int     `json:"epochs"`
	Batch        int     `json:"batch"`
	LearningRate float64 `json:"learning_rate"`
	TrainCount   int     `json:"train_count"`
	TestCount    int     `json:"test_count"`
	// ValCount holds out the last ValCount of the TrainCount training images
	// as a validation split scored after every epoch, so hyperparameters can
	// be chosen without looking at the test split; zero trains on them all.
	ValCount int `json:"val_count,omitempty"`
	// EvalFinalOnly scores the test and validation splits after the last
	// epoch only. Training is unchanged, so the final accuracies equal a run
	// that scores every epoch; the per-epoch curves then hold one value.
	EvalFinalOnly bool   `json:"-"`
	Seed          uint64 `json:"seed"`
	Workers       int    `json:"workers"`
	Gate          bool   `json:"gate,omitempty"`
	// GateSquash "softsign" selects dynamics.GateCurrentSoftsign and "state"
	// dynamics.GateCurrentState (the sigmoid gate that also sees the neuron's
	// voltage); empty keeps the sigmoid gate.
	GateSquash string `json:"gate_squash,omitempty"`
	// Activation is the core activation; empty means tanh.
	Activation string `json:"activation,omitempty"`
	// GPU trains with learning.NewGPUBatchTrainer: each minibatch's core
	// forward and backward run on the device, the encoder, readout and AdamW
	// on the host. Evaluation and --bench stay on the CPU.
	GPU bool `json:"gpu,omitempty"`
	// Cols groups this many adjacent image columns into one step (28/Cols
	// steps of 28*Cols pixels); zero means one column per step.
	Cols int `json:"cols,omitempty"`
	// Seq reads scripts/kws/prepare.py's COIMSEQ1 files (train.seq,
	// valid.seq, test.seq) from DataDir instead of the KMNIST IDX files;
	// valid.seq is then the validation split. Width and Classes come from
	// the files: the features of one frame and the number of labels.
	Seq     bool `json:"seq,omitempty"`
	Width   int  `json:"width,omitempty"`
	Classes int  `json:"classes,omitempty"`
	// Warmup is the fraction of all updates spent on the linear learning-rate
	// warmup before the cosine decay; zero keeps the default 0.3.
	Warmup float64 `json:"warmup,omitempty"`
	// Store is a connectome.Save subgraph store whose annotated edges replace
	// the uniform random topology; Nodes then is its node count.
	Store string `json:"store,omitempty"`
	// Rewire, with Store, replaces the store's edges by a null model of the
	// same size: "in-degree", "swap" or "uniform" (see rewire).
	Rewire string `json:"rewire,omitempty"`
	// InputTypePrefix, with Store, moves the nodes whose annotated cell type
	// starts with it to the front, so they are the input nodes; --input-nodes
	// must equal their count. The null model of Rewire keeps this order.
	InputTypePrefix string `json:"input_type_prefix,omitempty"`
	// Tie, with Store, ties the core parameters by annotated cell type
	// ("type", see tieByType); the gate parameters stay per node.
	// "type-shuffled" ties by the same labels permuted across the nodes
	// (shuffleTypes), a control with the same group sizes but no relation
	// between a node's group and its real type.
	Tie string `json:"tie,omitempty"`
	// Freeze lists parameter groups kept at their initial values: encoder,
	// weights, bias, tau, gate and readout (comma separated). Freezing
	// weights, bias, tau and gate leaves a fixed reservoir.
	Freeze string `json:"freeze,omitempty"`
	// Delays draws every edge's delay uniformly from 0..Delays steps; zero
	// keeps every edge undelayed. The GPU core refuses delayed edges.
	Delays int `json:"delays,omitempty"`
	// Dale fixes every edge's sign by its source node: a node is inhibitory
	// with probability Inhibitory and all its outgoing edges are negative,
	// otherwise positive (learning.Config.EdgeSigns, log-magnitude weights).
	// The GPU core trains them too; the host converts its weight gradient.
	Dale       bool    `json:"dale,omitempty"`
	Inhibitory float64 `json:"inhibitory,omitempty"`
	// TauMax, when above 2, draws each node's initial time constant
	// log-uniformly from [2, TauMax] instead of setting every tau to 2.
	TauMax float64 `json:"tau_max,omitempty"`
	// SelfLoops adds an edge from every node to itself, weight 0 at the
	// start, so each node can learn to inhibit (or excite) itself. Nodes
	// that already have one keep only theirs. It adds up to Nodes
	// parameters.
	SelfLoops bool `json:"self_loops,omitempty"`
	// TauHops sets each node's initial time constant by its hop distance
	// from the input nodes: comma-separated taus for 0, 1, 2, ... hops,
	// the last one also used for farther and unreachable nodes. It replaces
	// TauMax's draw.
	TauHops string `json:"tau_hops,omitempty"`
	// SpreadInputs, with Store, moves every edge that leaves an input node
	// to a uniformly drawn non-input target (spreadInputs). Each input keeps
	// its out-degree and the edge count is unchanged; it tests whether the
	// circuit funnelling its inputs through few nodes is what costs accuracy.
	SpreadInputs bool `json:"spread_inputs,omitempty"`
	// DropSelfLoops, with Store, moves every self edge the topology has
	// (a swap null model creates some) to another target of the same source
	// (dropSelfLoops), so the edge count and out-degrees stay the same.
	DropSelfLoops bool `json:"drop_self_loops,omitempty"`
	// Wiring "block8" draws each node's in-edges as whole aligned windows of
	// 8 consecutive source nodes (distinct windows; the last one is cut to
	// InDegree mod 8), instead of InDegree independent sources, so a
	// vectorized kernel can load a window without a gather. "tile8" also
	// groups the targets by eight: the eight nodes of an aligned group share
	// their InDegree/8 windows, so the edges form dense 8x8 tiles that
	// dynamics.Infer32 multiplies as small matrices. Empty keeps the uniform
	// random sources.
	Wiring string `json:"wiring,omitempty"`
	// Core "lif" swaps the continuous core for the spiking dynamics.LIF on
	// the same edges and initial weights, with a trainable base threshold in
	// [0.05, 1], v_reset 0, tau_syn 2 and the fast-sigmoid surrogate of
	// scale SurrogateScale. Adapt adds short-term threshold adaptation
	// (tau_adapt 20, beta 0.2) and Homeostasis the slow stabiliser (tau_rate
	// 50, target rate 0.1, eta 0.01, h_max 0.5). These are engineering values,
	// not measured ones. The spiking core is CPU-only and takes no gate.
	Core           string  `json:"core,omitempty"`
	SurrogateScale float64 `json:"surrogate_scale,omitempty"`
	Adapt          bool    `json:"adapt,omitempty"`
	Homeostasis    bool    `json:"homeostasis,omitempty"`
	// ChemChannels adds a trainable dynamics.Chemistry block of this many
	// channels (zero keeps the model without it). The other Chem fields are
	// zeroed while it is zero, so a run without chemistry records the same
	// settings as before the flags existed.
	ChemChannels int `json:"chem_channels,omitempty"`
	// ChemTau is every channel's concentration time constant in steps.
	ChemTau float64 `json:"chem_tau,omitempty"`
	// ChemKd is the receptors' dissociation constant; zero means
	// ChemTau*log(2), the steady concentration of a zero release gain.
	ChemKd float64 `json:"chem_kd,omitempty"`
	// ChemHill is the receptors' Hill exponent.
	ChemHill float64 `json:"chem_hill,omitempty"`
	// ChemSource names the nodes whose mean output releases each channel:
	// "all", "split" (K contiguous blocks, one per channel), "input",
	// "readout" or "hidden" (neither input nor readout).
	ChemSource string `json:"chem_source,omitempty"`
	// ChemReceptors is the fraction of (node, channel) pairs given a
	// receptor, drawn from the chemistry stream; 1 gives every node every
	// channel.
	ChemReceptors float64 `json:"chem_receptors,omitempty"`
	// ChemInit is the standard deviation of the initial receptor gains and
	// offsets; release gains start at 1 plus a tenth of it times N(0, 1).
	ChemInit float64 `json:"chem_init,omitempty"`
}

// columns is the number of image columns fed per step.
func (s settings) columns() int { return max(s.Cols, 1) }

// frameWidth is the number of values in one frame: one image column of
// side pixels, or one feature frame of a --seq file.
func (s settings) frameWidth() int {
	if s.Width > 0 {
		return s.Width
	}
	return side
}

// numClasses is the number of labels.
func (s settings) numClasses() int {
	if s.Classes > 0 {
		return s.Classes
	}
	return classes
}

// inputSize is the number of values fed per step.
func (s settings) inputSize() int { return s.frameWidth() * s.columns() }

type report struct {
	Settings   settings `json:"settings"`
	Parameters int64    `json:"parameters"`
	Edges      int      `json:"edges"`
	// TrainedParameters counts each tied group once; it equals Parameters
	// when nothing is tied.
	TrainedParameters int64     `json:"trained_parameters"`
	EpochAccuracy     []float64 `json:"epoch_test_accuracy"`
	// EpochValAccuracy and ValAccuracy score the --val-count split.
	EpochValAccuracy []float64 `json:"epoch_val_accuracy,omitempty"`
	TrainSeconds     float64   `json:"train_seconds"`
	Accuracy         float64   `json:"test_accuracy"`
	ValAccuracy      float64   `json:"val_accuracy,omitempty"`
}

// checkpoint is the state after a whole epoch. Resuming replays the earlier
// epochs' shuffles from the seed, so a resumed run takes the same batches and
// ends with the same trainer state as an uninterrupted one.
type checkpoint struct {
	Settings         settings                  `json:"settings"`
	Epochs           int                       `json:"epochs_done"`
	EpochAccuracy    []float64                 `json:"epoch_test_accuracy"`
	EpochValAccuracy []float64                 `json:"epoch_val_accuracy,omitempty"`
	TrainSeconds     float64                   `json:"train_seconds"`
	Trainer          learning.TrainingSnapshot `json:"trainer"`
}

func main() {
	var s settings
	flag.StringVar(&s.DataDir, "data-dir", "", "directory with the official KMNIST IDX gzip files (or, with --seq, train.seq, valid.seq and test.seq)")
	flag.BoolVar(&s.Seq, "seq", false, "read scripts/kws/prepare.py's COIMSEQ1 feature files from --data-dir; valid.seq is the validation split")
	flag.IntVar(&s.Nodes, "nodes", 512, "core nodes")
	flag.IntVar(&s.InputNodes, "input-nodes", 128, "nodes receiving the encoded column (the first ones)")
	flag.IntVar(&s.ReadoutNodes, "readout-nodes", 128, "nodes read by the classifier (the last ones)")
	flag.IntVar(&s.InDegree, "in-degree", 24, "incoming edges per node, sources drawn uniformly without repetition")
	flag.IntVar(&s.Epochs, "epochs", 8, "training epochs")
	flag.IntVar(&s.Batch, "batch", 128, "images per update")
	flag.Float64Var(&s.LearningRate, "lr", 3e-3, "peak AdamW learning rate (linear warmup over --warmup, then cosine decay)")
	flag.IntVar(&s.TrainCount, "train-count", 60000, "training images, from the start of the official train split")
	flag.IntVar(&s.TestCount, "test-count", 10000, "test images, from the start of the official test split")
	flag.BoolVar(&s.EvalFinalOnly, "eval-final-only", false, "score the test and validation splits after the last epoch only (same final numbers, faster)")
	flag.IntVar(&s.ValCount, "val-count", 0, "hold out the last N training images as a validation split scored every epoch; 0 trains on all of them")
	flag.Uint64Var(&s.Seed, "seed", 0, "initialization and shuffling seed")
	flag.IntVar(&s.Workers, "workers", runtime.NumCPU(), "goroutines computing gradients of one batch")
	flag.BoolVar(&s.Gate, "gate", false, "add the per-neuron input-current gate (dynamics.GateCurrent), initialized to the plain integrator")
	flag.StringVar(&s.GateSquash, "gate-squash", "", `with --gate, "softsign" squashes the gate without an exponential (dynamics.GateCurrentSoftsign); "state" adds a learnable per-neuron voltage term to the sigmoid gate (dynamics.GateCurrentState), initialized to zero`)
	flag.StringVar(&s.Activation, "activation", "", "core activation: tanh (default), softsign or softplus")
	flag.Float64Var(&s.Warmup, "warmup", 0, "fraction of updates spent on the linear learning-rate warmup; 0 keeps 0.3")
	flag.IntVar(&s.Cols, "cols", 0, "adjacent image columns (or --seq frames) fed per step; must divide the steps; 0 means 1")
	flag.StringVar(&s.Store, "store", "", "connectome.Save subgraph store whose edges replace the random topology (--nodes and --in-degree are then ignored)")
	flag.StringVar(&s.Tie, "tie", "", `with --store, tie the core weights, biases and time constants by annotated cell type: "type", or "type-shuffled" for the same labels permuted across nodes`)
	flag.StringVar(&s.Rewire, "rewire", "", `with --store, train on a null model of its edges: "in-degree" keeps each target's in-degree, "swap" keeps every in- and out-degree, "uniform" keeps only the edge count`)
	flag.StringVar(&s.InputTypePrefix, "input-type-prefix", "", "with --store, make the nodes whose cell type starts with this the input nodes; --input-nodes must equal their count")
	flag.StringVar(&s.Freeze, "freeze", "", "parameter groups kept at their initial values: encoder, weights, bias, tau, gate, theta, readout (comma separated)")
	flag.IntVar(&s.Delays, "delays", 0, "draw each edge's delay uniformly from 0..N steps (CPU core only)")
	flag.BoolVar(&s.Dale, "dale", false, "fix each edge's sign by its source node (Dale's law)")
	flag.Float64Var(&s.Inhibitory, "inhibitory", 0.5, "with --dale, the probability that a node is inhibitory")
	flag.Float64Var(&s.TauMax, "tau-max", 0, "draw each node's initial tau log-uniformly from [2, N] (0 keeps tau = 2)")
	flag.BoolVar(&s.SelfLoops, "self-loops", false, "add a self edge to every node, weight 0 at the start")
	flag.StringVar(&s.Wiring, "wiring", "", `"block8" draws each node's in-edges as aligned windows of 8 consecutive sources; "tile8" also makes each aligned group of 8 nodes share its windows (needs --nodes divisible by 8, tile8 also --in-degree divisible by 8; no --store)`)
	flag.BoolVar(&s.SpreadInputs, "spread-inputs", false, "with --store, move every edge leaving an input node to a random non-input target (same edge count and input out-degrees)")
	flag.BoolVar(&s.DropSelfLoops, "drop-self-loops", false, "with --store, move every self edge to another target of the same source (same edge count and out-degrees)")
	flag.StringVar(&s.TauHops, "tau-hops", "", `initial tau by hop distance from the input nodes, e.g. "1,3,15" (the last value covers farther nodes)`)
	flag.StringVar(&s.Core, "core", "", `"lif" trains the spiking core on the same edges (CPU only)`)
	flag.Float64Var(&s.SurrogateScale, "surrogate-scale", 5, "with --core lif, the fast-sigmoid surrogate scale")
	flag.BoolVar(&s.Adapt, "adapt", false, "with --core lif, add short-term threshold adaptation")
	flag.BoolVar(&s.Homeostasis, "homeostasis", false, "with --core lif, add the slow activity stabiliser")
	flag.BoolVar(&s.GPU, "gpu", false, "train each minibatch's core on the GPU (learning.NewGPUBatchTrainer) and evaluate the test split there in float32 (Trainer.PredictBatch)")
	flag.IntVar(&s.ChemChannels, "chem-channels", 0, "add a trainable activity-driven chemistry block (dynamics.Chemistry) with this many channels; 0 turns it off (CPU only)")
	flag.Float64Var(&s.ChemTau, "chem-tau", 5, "with --chem-channels, every channel's concentration time constant in steps")
	flag.Float64Var(&s.ChemKd, "chem-kd", 0, "with --chem-channels, the receptor dissociation constant; 0 means chem-tau*ln 2")
	flag.Float64Var(&s.ChemHill, "chem-hill", 2, "with --chem-channels, the receptor Hill exponent")
	flag.StringVar(&s.ChemSource, "chem-source", "all", `with --chem-channels, the releasing nodes of each channel: "all", "split", "input", "readout" or "hidden"`)
	flag.Float64Var(&s.ChemReceptors, "chem-receptors", 1, "with --chem-channels, the fraction of (node, channel) pairs that get a receptor; 1 is every node")
	flag.Float64Var(&s.ChemInit, "chem-init", .01, "with --chem-channels, the standard deviation of the initial receptor gains and offsets")
	reportPath := flag.String("report", "", "new file for the JSON training report")
	benchPath := flag.String("bench", "", "new file for a bench.Result measured after training")
	savePath := flag.String("save", "", "new file for the trained learning.TrainingSnapshot JSON")
	checkpointPath := flag.String("checkpoint", "", "file rewritten after every epoch; a run started with an existing checkpoint of the same settings resumes from it")
	loadPath := flag.String("load", "", "skip training: load this TrainingSnapshot JSON (or a --checkpoint file), evaluate it and (with --bench) measure it in this fresh process")
	prune := flag.Float64("prune", 0, "with --fast-predict, leave out this fraction of core edges with the smallest |weight| (learning.CompileFastPredictPruned); with --val-count the held-out training images are scored too, to choose the fraction")
	lean := flag.Bool("lean", false, "with --seq, --load, --fast-predict and --bench, measure the deployed footprint: keep the test clips as float32, score and time them with FastPredictor.Predict32 only, never build the training-side model")
	fastPredict := flag.Bool("fast-predict", false, "with --load, also score the test split with the float32 learning.FastPredictor, report its argmax agreement with Trainer.Predict, and measure it with --bench")
	machine := flag.String("machine", "", "machine name for the bench result (default: host name)")
	cpuProfile := flag.String("cpuprofile", "", "write a CPU profile of the run to this new file")
	flag.Parse()
	if *cpuProfile != "" {
		f, err := os.OpenFile(*cpuProfile, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o644)
		if err == nil {
			err = pprof.StartCPUProfile(f)
		}
		if err != nil {
			fmt.Fprintln(os.Stderr, "seqkmnist:", err)
			os.Exit(1)
		}
		defer f.Close()
		defer pprof.StopCPUProfile()
	}
	if s.DataDir == "" {
		fmt.Fprintln(os.Stderr, "usage: go run ./examples/seqkmnist --data-dir DIR [--report NEW.json] [--bench NEW.json]")
		os.Exit(2)
	}
	if *fastPredict && *loadPath == "" {
		fmt.Fprintln(os.Stderr, "seqkmnist: --fast-predict needs --load")
		os.Exit(2)
	}
	if *prune != 0 && !*fastPredict {
		fmt.Fprintln(os.Stderr, "seqkmnist: --prune needs --fast-predict")
		os.Exit(2)
	}
	if *lean && (!s.Seq || !*fastPredict || *benchPath == "") {
		fmt.Fprintln(os.Stderr, "seqkmnist: --lean needs --seq, --load, --fast-predict and --bench")
		os.Exit(2)
	}
	var err error
	if *lean {
		err = runLean(s, *loadPath, *benchPath, *machine, *prune)
	} else if *loadPath != "" {
		err = runLoaded(s, *loadPath, *benchPath, *machine, *fastPredict, *prune)
	} else {
		err = run(s, *reportPath, *benchPath, *savePath, *checkpointPath, *machine)
	}
	if err != nil {
		pprof.StopCPUProfile()
		fmt.Fprintln(os.Stderr, "seqkmnist:", err)
		os.Exit(1)
	}
}

// runLean measures a saved model the way it would run deployed: the process
// decodes the snapshot, compiles the float32 FastPredictor, keeps the test
// clips as one float32 block (as scripts/kws/latency.py keeps them for ONNX
// Runtime) and scores every clip with Predict32, timing the first 2000. It
// never builds the float64 training-side model, so the peak RSS is the
// runtime, the model and the float32 test clips.
// readSnapshot decodes a saved model, keeping the file's bytes only for the
// call so they are garbage before the test clips are read.
func readSnapshot(path string) (learning.TrainingSnapshot, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return learning.TrainingSnapshot{}, err
	}
	snapshot, err := decodeSnapshot(b)
	if err != nil {
		return learning.TrainingSnapshot{}, fmt.Errorf("%s: %w", path, err)
	}
	return snapshot, nil
}

func runLean(s settings, loadPath, benchPath, machine string, prune float64) error {
	ctx := context.Background()
	snapshot, err := readSnapshot(loadPath)
	if err != nil {
		return err
	}
	path := filepath.Join(s.DataDir, "test.seq")
	width, classes, err := seqShape(path)
	if err != nil {
		return err
	}
	s.Width, s.Classes = width, classes
	if in := snapshot.Config.InputSize; in > width && in%width == 0 {
		s.Cols = in / width
	}
	if snapshot.Config.InputSize != s.inputSize() || snapshot.Config.OutputSize != classes {
		return fmt.Errorf("%s reads %d values per step into %d classes, %s has %d and %d", loadPath, snapshot.Config.InputSize, snapshot.Config.OutputSize, path, s.inputSize(), classes)
	}
	xs, ys, err := readSeq32(path, s.TestCount, s.columns())
	if err != nil {
		return err
	}
	net, err := learning.NewNetwork(snapshot.Config)
	if err != nil {
		return err
	}
	fp, err := net.CompileFastPredictPruned(snapshot.Parameters, prune)
	if err != nil {
		return err
	}
	runtime.GOMAXPROCS(1)
	correct := 0
	for i, x := range xs {
		logits, err := fp.Predict32(ctx, x)
		if err != nil {
			return err
		}
		if argmax(logits) == ys[i] {
			correct++
		}
	}
	accuracy := float64(correct) / float64(len(xs))
	fmt.Printf("lean fast predict: test %.4f on %d clips\n", accuracy, len(xs))
	latency, err := bench.Measure(ctx, 50, min(2000, len(xs)), func(ctx context.Context, i int) error {
		_, err := fp.Predict32(ctx, xs[i])
		return err
	})
	if err != nil {
		return err
	}
	c := snapshot.Config.Dynamics
	s.Nodes, s.Gate, s.Activation = c.Nodes, c.Gate != "", c.Activation
	if c.Nodes > 0 {
		s.InDegree = len(c.Sources) / c.Nodes
	}
	model := modelName(s) + "-fast32-lean"
	parameters := bench.CountParameters(snapshot.Parameters)
	trainable := bench.CountTrainable(snapshot.Parameters, snapshot.Options)
	notes := []string{
		fmt.Sprintf("one sequence per call (%d steps of %d values), float32 input through FastPredictor.Predict32", len(xs[0]), s.inputSize()),
		"peak RSS covers decoding the snapshot, the float32 predictor and the float32 test clips; no training-side model is built",
	}
	if dropped := len(c.Sources) - fp.CoreEdges(); dropped > 0 {
		model += fmt.Sprintf("-pruned%d", dropped)
		parameters, trainable = parameters-int64(dropped), trainable-int64(dropped)
		notes = append(notes, fmt.Sprintf("%d core edges with the smallest |weight| pruned; parameter counts exclude them", dropped))
	}
	result := bench.Result{
		SchemaVersion: bench.SchemaVersion, Framework: "coimnet", Model: model,
		Task: benchTask(s), Split: fmt.Sprintf("first:%d", len(xs)),
		Host: bench.CurrentHost(machine, ""), Parameters: parameters, Trainable: trainable,
		PeakRSSBytes: bench.PeakRSS(), Device: "cpu", Threads: 1, Latency: latency,
		Quality: map[string]float64{"accuracy": accuracy}, Higher: []string{"accuracy"}, Notes: notes,
	}
	if err := result.Validate(); err != nil {
		return err
	}
	return writeNew(benchPath, result)
}

// runLoaded evaluates a saved model in a process that never trained, so the
// measured peak memory covers loading the model and the test images only
// (and, with --prune and --val-count, the held-out training images).
func runLoaded(s settings, loadPath, benchPath, machine string, fast bool, prune float64) error {
	ctx := context.Background()
	b, err := os.ReadFile(loadPath)
	if err != nil {
		return err
	}
	snapshot, err := decodeSnapshot(b)
	if err != nil {
		return fmt.Errorf("%s: %w", loadPath, err)
	}
	if s.Seq {
		w, _, err := seqShape(filepath.Join(s.DataDir, "test.seq"))
		if err != nil {
			return err
		}
		s.Width = w
	}
	if in := snapshot.Config.InputSize; in > s.frameWidth() && in%s.frameWidth() == 0 {
		s.Cols = in / s.frameWidth()
	}
	testX, testY, err := readData(&s, "test", s.TestCount)
	if err != nil {
		return err
	}
	if snapshot.Config.InputSize != s.inputSize() || snapshot.Config.OutputSize != s.numClasses() {
		return fmt.Errorf("%s reads %d values per step into %d classes, the data has %d and %d", loadPath, snapshot.Config.InputSize, snapshot.Config.OutputSize, s.inputSize(), s.numClasses())
	}
	tr, err := learning.RestoreTrainer(snapshot)
	if err != nil {
		return err
	}
	defer tr.Close()
	acc, err := evaluate(ctx, tr, testX, testY, s.Workers)
	if err != nil {
		return err
	}
	fmt.Printf("loaded %s: test %.4f\n", loadPath, acc)
	var fp *learning.FastPredictor
	if fast {
		net, err := learning.NewNetwork(snapshot.Config)
		if err != nil {
			return err
		}
		if fp, err = net.CompileFastPredictPruned(snapshot.Parameters, prune); err != nil {
			return err
		}
		label := "fast predict"
		if prune > 0 {
			label = fmt.Sprintf("fast predict pruned %g (%d of %d core edges)", prune, fp.CoreEdges(), len(snapshot.Config.Dynamics.Sources))
			if s.ValCount > 0 || s.Seq {
				valX, valY, err := validation(&s)
				if err != nil {
					return err
				}
				a, err := compareFast(ctx, tr, fp, valX, valY)
				if err != nil {
					return err
				}
				fmt.Printf("%s: val %.4f, argmax agrees with the unpruned model on %d of %d images\n", label, a.accuracy, a.agree, len(valX))
			}
		}
		a, err := compareFast(ctx, tr, fp, testX, testY)
		if err != nil {
			return err
		}
		fmt.Printf("%s: test %.4f, argmax agrees on %d of %d images, max |logit difference| %.3g\n", label, a.accuracy, a.agree, len(testX), a.maxDiff)
		acc = a.accuracy
	}
	if benchPath == "" {
		return nil
	}
	c := snapshot.Config.Dynamics
	s.Nodes, s.Gate, s.Activation = c.Nodes, c.Gate != "", c.Activation
	if c.Chemistry != nil {
		s.ChemChannels = len(c.Chemistry.Channels)
	}
	switch c.Gate {
	case dynamics.GateCurrentSoftsign:
		s.GateSquash = "softsign"
	case dynamics.GateCurrentState:
		s.GateSquash = "state"
	}
	if c.Nodes > 0 {
		s.InDegree = len(c.Sources) / c.Nodes
	}
	return measure(ctx, tr, fp, s, testX, testY, acc, machine, benchPath)
}

// checkGateSquash accepts an empty --gate-squash, or "softsign" or "state"
// together with --gate.
func checkGateSquash(s settings) error {
	if s.GateSquash == "" {
		return nil
	}
	if (s.GateSquash != "softsign" && s.GateSquash != "state") || !s.Gate {
		return errors.New(`--gate-squash takes "softsign" or "state" and needs --gate`)
	}
	return nil
}

func run(s settings, reportPath, benchPath, savePath, checkpointPath, machine string) error {
	ctx := context.Background()
	var topo *topology
	if s.Store != "" {
		t, err := loadStore(ctx, s.Store)
		if err != nil {
			return err
		}
		if s.InputTypePrefix != "" {
			var inputs int
			t, inputs = inputsFirst(t, s.InputTypePrefix)
			if inputs != s.InputNodes {
				return fmt.Errorf("--input-type-prefix %q matches %d nodes but --input-nodes is %d", s.InputTypePrefix, inputs, s.InputNodes)
			}
		}
		if t, err = rewire(t, s.Rewire, s.Seed); err != nil {
			return err
		}
		if s.SpreadInputs {
			if t, err = spreadInputs(t, s.InputNodes, s.Seed); err != nil {
				return err
			}
		}
		if s.DropSelfLoops {
			if s.SelfLoops {
				return errors.New("--drop-self-loops and --self-loops contradict each other; pass one")
			}
			if t, err = dropSelfLoops(t, s.Seed); err != nil {
				return err
			}
		}
		topo, s.Nodes, s.InDegree = &t, t.nodes, (len(t.sources)+t.nodes/2)/t.nodes
	} else if s.Rewire != "" || s.Tie != "" || s.InputTypePrefix != "" || s.SpreadInputs || s.DropSelfLoops {
		return errors.New("--rewire, --tie, --input-type-prefix, --spread-inputs and --drop-self-loops need --store")
	}
	if s.Wiring != "" && ((s.Wiring != "block8" && s.Wiring != "tile8") || s.Store != "" || s.Nodes%8 != 0 || (s.Wiring == "tile8" && s.InDegree%8 != 0)) {
		return errors.New(`--wiring takes "block8" or "tile8", needs --nodes (and for tile8 --in-degree) divisible by 8 and does not combine with --store`)
	}
	if s.Tie != "" && ((s.Tie != "type" && s.Tie != "type-shuffled") || s.Dale || s.Core != "") {
		return errors.New(`--tie takes "type" or "type-shuffled" and does not combine with --dale or --core`)
	}
	if s.InputNodes > s.Nodes || s.ReadoutNodes > s.Nodes || s.InDegree > s.Nodes || s.Batch < 1 || s.Epochs < 1 {
		return errors.New("input/readout nodes and in-degree must not exceed nodes; batch and epochs must be positive")
	}
	if err := checkGateSquash(s); err != nil {
		return err
	}
	if s.Cols < 0 || (!s.Seq && side%s.columns() != 0) {
		return fmt.Errorf("--cols must divide %d", side)
	}
	if s.Seq && s.ValCount != 0 {
		return errors.New("--seq scores valid.seq as the validation split; drop --val-count")
	}
	if !s.Dale {
		s.Inhibitory = 0
	}
	switch s.Core {
	case "":
		if s.Adapt || s.Homeostasis {
			return errors.New("--adapt and --homeostasis need --core lif")
		}
		s.SurrogateScale = 0
	case "lif":
		if s.Gate || s.Activation != "" || s.SurrogateScale <= 0 {
			return errors.New("--core lif takes no gate or activation and needs a positive --surrogate-scale")
		}
	default:
		return fmt.Errorf(`--core takes "lif", not %q`, s.Core)
	}
	if s.Warmup < 0 || s.Warmup >= 1 {
		return errors.New("--warmup must be within [0, 1)")
	}
	if s.Delays < 0 || s.Inhibitory < 0 || s.Inhibitory > 1 || (s.TauMax != 0 && s.TauMax <= 2) {
		return errors.New("--delays must be non-negative, --inhibitory within [0, 1] and --tau-max above 2")
	}
	if s.SelfLoops && (s.Dale || s.Tie != "") {
		return errors.New("--self-loops takes no --dale (a self edge would get its source's sign) or --tie")
	}
	if s.TauHops != "" {
		if s.TauMax != 0 {
			return errors.New("--tau-hops and --tau-max both set the initial tau; pass one")
		}
		if _, err := parseTauHops(s.TauHops); err != nil {
			return err
		}
	}
	trainable := learning.DefaultOptions().Trainable
	trainable.Gate, trainable.Theta = s.Gate, s.Core == "lif"
	trainable, err := freeze(trainable, s.Freeze)
	if err != nil {
		return err
	}
	s = normalizeChemistry(s)
	if err := checkChemistry(s); err != nil {
		return err
	}
	trainX, trainY, err := readData(&s, "train", s.TrainCount)
	if err != nil {
		return err
	}
	testX, testY, err := readData(&s, "test", s.TestCount)
	if err != nil {
		return err
	}
	var valX [][][]float64
	var valY []int
	if s.Seq {
		valX, valY, err = readData(&s, "valid", math.MaxInt)
	} else {
		trainX, valX, trainY, valY, err = holdOut(trainX, trainY, s.ValCount)
	}
	if err != nil {
		return err
	}
	cfg, params, tiedAway := build(s, topo)
	steps := s.Epochs * (len(trainX) / s.Batch)
	o := learning.DefaultOptions()
	o.LearningRate = s.LearningRate
	o.Loss = learning.LossSoftmaxCrossEntropy
	o.AccumulateSteps = s.Batch
	o.Trainable = trainable
	o.Trainable.Chemistry = s.ChemChannels > 0
	o.Schedule = schedule(s, steps)
	rep := report{Settings: s, Parameters: bench.CountParameters(params), Edges: len(cfg.Dynamics.Sources)}
	rep.TrainedParameters = rep.Parameters - int64(tiedAway)
	if cfg.LIF != nil {
		rep.Edges = len(cfg.LIF.Sources)
	}
	resumed, err := readCheckpoint(checkpointPath, s)
	if err != nil {
		return err
	}
	var tr *learning.Trainer
	done, elapsed := 0, 0.0
	switch {
	case resumed != nil && s.GPU:
		tr, err = learning.RestoreGPUBatchTrainer(ctx, resumed.Trainer)
	case resumed != nil:
		tr, err = learning.RestoreTrainer(resumed.Trainer)
	case s.GPU:
		tr, err = learning.NewGPUBatchTrainer(ctx, cfg, params, o)
	default:
		tr, err = learning.NewTrainer(cfg, params, o)
	}
	if err != nil {
		return err
	}
	defer tr.Close()
	if resumed != nil {
		done, elapsed, rep.EpochAccuracy, rep.EpochValAccuracy = resumed.Epochs, resumed.TrainSeconds, resumed.EpochAccuracy, resumed.EpochValAccuracy
		fmt.Printf("resuming from %s after epoch %d\n", checkpointPath, done-1)
	}
	if info, ok := tr.GPUAdapterInfo(); ok {
		fmt.Printf("training the core on %s (%s, %s)\n", info.Forward.Adapter, info.Forward.Backend, info.Forward.DeviceType)
	}
	fmt.Printf("nodes %d edges %d parameters %d updates %d\n", s.Nodes, rep.Edges, rep.Parameters, steps)
	rng := rand.New(rand.NewPCG(s.Seed, 99))
	order := make([]int, len(trainX))
	for i := range order {
		order[i] = i
	}
	shuffle := func() { rng.Shuffle(len(order), func(i, j int) { order[i], order[j] = order[j], order[i] }) }
	for range done {
		shuffle()
	}
	start := time.Now().Add(-time.Duration(elapsed * float64(time.Second)))
	for epoch := done; epoch < s.Epochs; epoch++ {
		shuffle()
		var loss float64
		for b := 0; b+s.Batch <= len(order); b += s.Batch {
			inputs := make([][][]float64, s.Batch)
			targets := make([][]float64, s.Batch)
			for i := range inputs {
				k := order[b+i]
				inputs[i] = trainX[k]
				targets[i] = oneHot(trainY[k], s.numClasses())
			}
			results, err := tr.StepBatch(ctx, inputs, targets, s.Workers)
			if err != nil {
				return err
			}
			loss = 0
			for _, r := range results {
				loss += r.Loss / float64(len(results))
			}
		}
		if s.EvalFinalOnly && epoch < s.Epochs-1 {
			fmt.Printf("epoch %d batch loss %.3f (%.0fs)\n", epoch, loss, time.Since(start).Seconds())
			if checkpointPath != "" {
				c := checkpoint{Settings: s, Epochs: epoch + 1, EpochAccuracy: rep.EpochAccuracy, EpochValAccuracy: rep.EpochValAccuracy, TrainSeconds: time.Since(start).Seconds(), Trainer: tr.Snapshot()}
				if err := writeAtomic(checkpointPath, c); err != nil {
					return err
				}
			}
			continue
		}
		evalFn := evaluate
		if s.GPU {
			evalFn = evaluateBatched
		}
		acc, err := evalFn(ctx, tr, testX, testY, s.Workers)
		if err != nil {
			return err
		}
		rep.EpochAccuracy = append(rep.EpochAccuracy, acc)
		val := ""
		if len(valX) > 0 {
			vacc, err := evalFn(ctx, tr, valX, valY, s.Workers)
			if err != nil {
				return err
			}
			rep.EpochValAccuracy = append(rep.EpochValAccuracy, vacc)
			val = fmt.Sprintf(" val %.4f", vacc)
		}
		fmt.Printf("epoch %d batch loss %.3f%s test %.4f (%.0fs)\n", epoch, loss, val, acc, time.Since(start).Seconds())
		if checkpointPath != "" {
			c := checkpoint{Settings: s, Epochs: epoch + 1, EpochAccuracy: rep.EpochAccuracy, EpochValAccuracy: rep.EpochValAccuracy, TrainSeconds: time.Since(start).Seconds(), Trainer: tr.Snapshot()}
			if err := writeAtomic(checkpointPath, c); err != nil {
				return err
			}
		}
	}
	rep.TrainSeconds = time.Since(start).Seconds()
	rep.Accuracy = rep.EpochAccuracy[len(rep.EpochAccuracy)-1]
	if n := len(rep.EpochValAccuracy); n > 0 {
		rep.ValAccuracy = rep.EpochValAccuracy[n-1]
	}
	if reportPath != "" {
		if err := writeNew(reportPath, rep); err != nil {
			return err
		}
	}
	if savePath != "" {
		if err := writeNew(savePath, tr.Snapshot()); err != nil {
			return err
		}
	}
	if benchPath != "" {
		return measure(ctx, tr, nil, s, testX, testY, rep.Accuracy, machine, benchPath)
	}
	return nil
}

// build lays out the sparse topology (topo, or uniform random sources when
// topo is nil) and the seeded initialization: each weight N(0, 1/in-degree of
// its target), encoder N(0, 1/28), readout U(-1/sqrt(r), 1/sqrt(r)), zero bias
// and tau = 2.
func build(s settings, topo *topology) (learning.Config, learning.Parameters, int) {
	rng := rand.New(rand.NewPCG(s.Seed, 1))
	var sources, targets []int
	if topo != nil {
		sources, targets = append([]int(nil), topo.sources...), append([]int(nil), topo.targets...)
	} else if s.Wiring == "block8" {
		sources, targets = block8Wiring(rng, s.Nodes, s.InDegree)
	} else if s.Wiring == "tile8" {
		sources, targets = tile8Wiring(rng, s.Nodes, s.InDegree)
	} else {
		for t := 0; t < s.Nodes; t++ {
			for _, src := range rng.Perm(s.Nodes)[:s.InDegree] {
				sources, targets = append(sources, src), append(targets, t)
			}
		}
	}
	base := len(sources)
	if s.SelfLoops {
		sources, targets = addSelfLoops(s.Nodes, sources, targets)
	}
	degree := make([]int, s.Nodes)
	for _, t := range targets[:base] {
		degree[t]++
	}
	inputNodes := make([]int, s.InputNodes)
	for i := range inputNodes {
		inputNodes[i] = i
	}
	readoutNodes := make([]int, s.ReadoutNodes)
	for i := range readoutNodes {
		readoutNodes[i] = s.Nodes - s.ReadoutNodes + i
	}
	cfg := learning.Config{
		Dynamics:     dynamics.Config{Nodes: s.Nodes, Sources: sources, Targets: targets, DT: 1, Activation: activation(s)},
		InputSize:    s.inputSize(),
		OutputSize:   s.numClasses(),
		InputNodes:   inputNodes,
		ReadoutNodes: readoutNodes,
	}
	normal := func(n int, std float64) []float64 {
		v := make([]float64, n)
		for i := range v {
			v[i] = rng.NormFloat64() * std
		}
		return v
	}
	readout := make([]float64, s.ReadoutNodes*s.numClasses())
	bound := 1 / math.Sqrt(float64(s.ReadoutNodes))
	for i := range readout {
		readout[i] = (2*rng.Float64() - 1) * bound
	}
	weights := make([]float64, len(sources))
	// Added self-loops take no draw and start at 0, so the base edges and
	// every later draw stay as without them.
	for e, t := range targets[:base] {
		weights[e] = rng.NormFloat64() * (1 / math.Sqrt(float64(degree[t])))
	}
	logTau := make([]float64, s.Nodes)
	for i := range logTau {
		logTau[i] = math.Log(2)
	}
	p := learning.Parameters{
		Core:    dynamics.Parameters{Weights: weights, Bias: make([]float64, s.Nodes), LogTau: logTau},
		Encoder: normal(s.inputSize()*s.InputNodes, 1/math.Sqrt(float64(s.inputSize()))),
		Readout: readout,
	}
	// The optional mechanisms draw from their own streams, so turning one on
	// leaves the topology and every other initial value unchanged.
	if s.Delays > 0 {
		r := rand.New(rand.NewPCG(s.Seed, 3))
		cfg.Dynamics.Delays = make([]int, len(sources))
		for e := range cfg.Dynamics.Delays {
			cfg.Dynamics.Delays[e] = r.IntN(s.Delays + 1)
		}
	}
	if s.Dale {
		r := rand.New(rand.NewPCG(s.Seed, 4))
		sign := make([]int8, s.Nodes)
		for i := range sign {
			sign[i] = 1
			if r.Float64() < s.Inhibitory {
				sign[i] = -1
			}
		}
		cfg.EdgeSigns = make([]int8, len(sources))
		for e, src := range sources {
			cfg.EdgeSigns[e] = sign[src]
			weights[e] = math.Log(math.Abs(weights[e]))
		}
	}
	if s.TauMax > 0 {
		r := rand.New(rand.NewPCG(s.Seed, 5))
		for i := range logTau {
			logTau[i] = math.Log(2) + r.Float64()*(math.Log(s.TauMax)-math.Log(2))
		}
	}
	if s.TauHops != "" {
		taus, _ := parseTauHops(s.TauHops) // validated before build
		for i, h := range hopDistances(s.Nodes, sources, targets, inputNodes) {
			if h < 0 || h >= len(taus) {
				h = len(taus) - 1
			}
			logTau[i] = math.Log(taus[h])
		}
	}
	if s.Core == "lif" {
		d := cfg.Dynamics
		lif := dynamics.LIFConfig{
			Nodes: d.Nodes, Sources: d.Sources, Targets: d.Targets, Delays: d.Delays, DT: d.DT,
			TauSyn: 2, ThetaMin: 0.05, ThetaMax: 1, VReset: 0,
			Surrogate: dynamics.LIFSurrogate{Kind: "fast_sigmoid", Scale: s.SurrogateScale},
		}
		if s.Adapt {
			lif.Adaptation = dynamics.LIFAdaptation{Enabled: true, TauAdapt: 20, Beta: 0.2}
		}
		if s.Homeostasis {
			lif.Homeostasis = &dynamics.LIFHomeostasis{Enabled: true, TauRate: 50, TargetRate: 0.1, Eta: 0.01, HMax: 0.5}
		}
		cfg.Dynamics, cfg.LIF = dynamics.Config{}, &lif
		p.ThetaRaw = make([]float64, s.Nodes)
	}
	if s.Gate {
		cfg.Dynamics.Gate = dynamics.GateCurrent
		switch s.GateSquash {
		case "softsign":
			cfg.Dynamics.Gate = dynamics.GateCurrentSoftsign
		case "state":
			cfg.Dynamics.Gate = dynamics.GateCurrentState
			// Zero gate_state starts exactly as the plain sigmoid gate.
			p.Core.GateState = make([]float64, s.Nodes)
		}
		p.Core.GateGain, p.Core.GateBias = make([]float64, s.Nodes), make([]float64, s.Nodes)
	}
	if s.ChemChannels > 0 {
		cfg.Dynamics.Chemistry, p.Core.ChemRelease, p.Core.ChemGain, p.Core.ChemOffset = buildChemistry(s)
	}
	tiedAway := 0
	if topo != nil && s.Tie != "" {
		types := topo.types
		if s.Tie == "type-shuffled" {
			types = shuffleTypes(types, s.Seed)
		}
		cfg.Sharing, tiedAway = tieByType(types, sources, targets, &p)
	}
	return cfg, p, tiedAway
}

// freeze turns off the training of each named parameter group.
func freeze(t learning.Trainable, list string) (learning.Trainable, error) {
	if list == "" {
		return t, nil
	}
	for _, name := range strings.Split(list, ",") {
		switch strings.TrimSpace(name) {
		case "encoder":
			t.Encoder = false
		case "weights":
			t.Weights = false
		case "bias":
			t.Bias = false
		case "tau":
			t.Tau = false
		case "gate":
			t.Gate = false
		case "theta":
			t.Theta = false
		case "readout":
			t.Readout = false
		default:
			return t, fmt.Errorf("--freeze: unknown parameter group %q", name)
		}
	}
	return t, nil
}

// normalizeChemistry zeroes the chemistry settings of a run without the
// block, so its recorded settings and checkpoints match a run made before
// the flags existed.
func normalizeChemistry(s settings) settings {
	if s.ChemChannels == 0 {
		s.ChemTau, s.ChemKd, s.ChemHill, s.ChemSource, s.ChemReceptors, s.ChemInit = 0, 0, 0, "", 0, 0
	}
	return s
}

func checkChemistry(s settings) error {
	if s.ChemChannels == 0 {
		return nil
	}
	if s.ChemChannels < 0 || s.ChemChannels > dynamics.MaxChemistryChannels {
		return fmt.Errorf("--chem-channels must be in [0, %d]", dynamics.MaxChemistryChannels)
	}
	if s.GPU {
		return errors.New("--chem-channels runs on the CPU core only; drop --gpu")
	}
	if s.Core != "" {
		return errors.New("--chem-channels needs the continuous core; drop --core")
	}
	if s.ChemTau <= 0 || s.ChemKd < 0 || s.ChemHill <= 0 || s.ChemReceptors <= 0 || s.ChemReceptors > 1 || s.ChemInit < 0 {
		return errors.New("--chem-tau and --chem-hill must be positive, --chem-kd and --chem-init nonnegative and --chem-receptors in (0, 1]")
	}
	switch s.ChemSource {
	case "all", "input", "readout":
	case "split":
		if s.ChemChannels > s.Nodes {
			return errors.New(`--chem-source "split" needs at most one channel per node`)
		}
	case "hidden":
		if s.InputNodes+s.ReadoutNodes >= s.Nodes {
			return errors.New(`--chem-source "hidden" needs nodes that are neither input nor readout`)
		}
	default:
		return fmt.Errorf("unknown --chem-source %q", s.ChemSource)
	}
	return nil
}

// buildChemistry declares the chemistry block and draws its initial values
// from a PCG stream of its own, so the base model's initialization is the
// same with and without it. The effect range is gamma in [0, 3] and
// |beta| <= 1, fixed engineering bounds.
func buildChemistry(s settings) (*dynamics.Chemistry, []float64, []float64, []float64) {
	rng := rand.New(rand.NewPCG(s.Seed, 7))
	kd := s.ChemKd
	if kd == 0 {
		kd = s.ChemTau * math.Ln2
	}
	c := &dynamics.Chemistry{GammaMin: 0, GammaMax: 3, BetaAbsMax: 1}
	readoutStart := s.Nodes - s.ReadoutNodes
	for k := 0; k < s.ChemChannels; k++ {
		var sources []int
		for j := 0; j < s.Nodes; j++ {
			var keep bool
			switch s.ChemSource {
			case "all":
				keep = true
			case "split":
				keep = j*s.ChemChannels/s.Nodes == k
			case "input":
				keep = j < s.InputNodes
			case "readout":
				keep = j >= readoutStart
			case "hidden":
				keep = j >= s.InputNodes && j < readoutStart
			}
			if keep {
				sources = append(sources, j)
			}
		}
		c.Channels = append(c.Channels, dynamics.ChemistryChannel{Tau: s.ChemTau, Kd: kd, Hill: s.ChemHill, Sources: sources})
	}
	for i := 0; i < s.Nodes; i++ {
		for k := 0; k < s.ChemChannels; k++ {
			if s.ChemReceptors >= 1 || rng.Float64() < s.ChemReceptors {
				c.Receptors = append(c.Receptors, dynamics.ChemistryReceptor{Node: i, Channel: k})
			}
		}
	}
	release := make([]float64, s.ChemChannels)
	for k := range release {
		release[k] = 1 + s.ChemInit/10*rng.NormFloat64()
	}
	gain, offset := make([]float64, len(c.Receptors)), make([]float64, len(c.Receptors))
	for e := range gain {
		gain[e], offset[e] = s.ChemInit*rng.NormFloat64(), s.ChemInit*rng.NormFloat64()
	}
	return c, release, gain, offset
}

func oneHot(label, n int) []float64 {
	v := make([]float64, n)
	v[label] = 1
	return v
}

func argmax(v []float64) int {
	best := 0
	for i, x := range v {
		if x > v[best] {
			best = i
		}
	}
	return best
}

func evaluate(ctx context.Context, tr *learning.Trainer, xs [][][]float64, ys []int, workers int) (float64, error) {
	snapshot := tr.Snapshot()
	n, err := learning.NewNetwork(snapshot.Config)
	if err != nil {
		return 0, err
	}
	correct := make([]bool, len(xs))
	errs := make(chan error, workers)
	for w := 0; w < workers; w++ {
		go func(w int) {
			for i := w; i < len(xs); i += workers {
				logits, err := n.Predict(ctx, snapshot.Parameters, xs[i])
				if err != nil {
					errs <- err
					return
				}
				correct[i] = argmax(logits) == ys[i]
			}
			errs <- nil
		}(w)
	}
	for w := 0; w < workers; w++ {
		if err := <-errs; err != nil {
			return 0, err
		}
	}
	count := 0
	for _, c := range correct {
		if c {
			count++
		}
	}
	return float64(count) / float64(len(xs)), nil
}

// evaluateBatched is evaluate through Trainer.PredictBatch, so a --gpu
// trainer runs the test episodes' core on the device in float32, in chunks of
// evalChunk images.
func evaluateBatched(ctx context.Context, tr *learning.Trainer, xs [][][]float64, ys []int, workers int) (float64, error) {
	const evalChunk = 256
	count := 0
	for start := 0; start < len(xs); start += evalChunk {
		end := min(start+evalChunk, len(xs))
		logits, err := tr.PredictBatch(ctx, xs[start:end], workers)
		if err != nil {
			return 0, err
		}
		for i, l := range logits {
			if argmax(l) == ys[start+i] {
				count++
			}
		}
	}
	return float64(count) / float64(len(xs)), nil
}

// measure times Trainer.Predict (or fp.Predict when fp is not nil) one image
// per call on one thread, the same protocol as scripts/research/seqlab.py
// --bench. accuracy is the one the timed path scored.
func measure(ctx context.Context, tr *learning.Trainer, fp *learning.FastPredictor, s settings, xs [][][]float64, ys []int, accuracy float64, machine, path string) error {
	runtime.GOMAXPROCS(1)
	samples := min(2000, len(xs))
	predict := tr.Predict
	model, notes := modelName(s), []string{fmt.Sprintf("one sequence per call (%d steps of %d values); peak RSS covers this process (training too unless --load)", len(xs[0]), s.inputSize())}
	if fp != nil {
		predict = fp.Predict
		model += "-fast32"
		notes = append(notes, "learning.FastPredictor: float32 core (dynamics.Infer32), float32 encoder and readout loops without a tape")
	}
	snapshot := tr.Snapshot()
	parameters := bench.CountParameters(snapshot.Parameters)
	trainable := bench.CountTrainable(snapshot.Parameters, snapshot.Options)
	if fp != nil {
		if dropped := len(snapshot.Config.Dynamics.Sources) - fp.CoreEdges(); dropped > 0 {
			model += fmt.Sprintf("-pruned%d", dropped)
			parameters, trainable = parameters-int64(dropped), trainable-int64(dropped)
			notes = append(notes, fmt.Sprintf("%d core edges with the smallest |weight| pruned; parameter counts exclude them", dropped))
		}
	}
	latency, err := bench.Measure(ctx, 50, samples, func(ctx context.Context, i int) error {
		_, err := predict(ctx, xs[i])
		return err
	})
	if err != nil {
		return err
	}
	result := bench.Result{
		SchemaVersion: bench.SchemaVersion, Framework: "coimnet",
		Model: model,
		Task:  benchTask(s), Split: fmt.Sprintf("first:%d", len(xs)),
		Host:       bench.CurrentHost(machine, ""),
		Parameters: parameters,
		Trainable:  trainable,
		// After --load the peak covers loading and evaluation only; after
		// training in the same process it is an upper bound.
		PeakRSSBytes: bench.PeakRSS(),
		Device:       "cpu", Threads: 1, Latency: latency,
		Quality: map[string]float64{"accuracy": accuracy},
		Higher:  []string{"accuracy"},
		Notes:   notes,
	}
	if err := result.Validate(); err != nil {
		return err
	}
	return writeNew(path, result)
}

// schedule warms the learning rate up linearly over the --warmup fraction of
// all updates (30% by default) and then decays it along a cosine to a
// thousandth of the peak at the last update.
func schedule(s settings, steps int) *learning.Schedule {
	warmup := uint64(steps * 3 / 10)
	if s.Warmup > 0 {
		warmup = uint64(float64(steps) * s.Warmup)
	}
	return &learning.Schedule{Kind: learning.ScheduleCosine, WarmupUpdates: warmup, DecayUpdates: uint64(steps) - warmup, FinalFactor: 1e-3}
}

// benchTask names the benchmark task: column-sequential KMNIST, or with
// --seq the test.seq of the data directory, which scripts/kws/latency.py
// names the same way.
func benchTask(s settings) string {
	if s.Seq {
		return "coimseq-" + filepath.Base(filepath.Clean(s.DataDir)) + "-test"
	}
	return "kmnist-t10k-column-sequence"
}

func modelName(s settings) string {
	name := fmt.Sprintf("sparse-core-n%d-k%d", s.Nodes, s.InDegree)
	if s.Store != "" {
		name = fmt.Sprintf("store-%s-n%d-k%d", strings.TrimSuffix(filepath.Base(s.Store), filepath.Ext(s.Store)), s.Nodes, s.InDegree)
		if s.Rewire != "" {
			name += "-rewire-" + s.Rewire
		}
		if s.SpreadInputs {
			name += "-spread"
		}
		if s.DropSelfLoops {
			name += "-noself"
		}
	}
	if c := s.columns(); c > 1 {
		name += fmt.Sprintf("-cols%d", c)
	}
	if s.SelfLoops {
		name += "-self"
	}
	if s.Wiring != "" {
		name += "-" + s.Wiring
	}
	if s.TauHops != "" {
		name += "-tauhops" + strings.ReplaceAll(s.TauHops, ",", "_")
	}
	if a := activation(s); a != "tanh" {
		name += "-" + a
	}
	if s.Gate {
		name += "-gate"
		if s.GateSquash != "" {
			name += "-" + s.GateSquash
		}
	}
	if s.ChemChannels > 0 {
		name += fmt.Sprintf("-chem%d", s.ChemChannels)
	}
	if s.Warmup > 0 {
		name += fmt.Sprintf("-warmup%g", s.Warmup)
	}
	return name
}

func activation(s settings) string {
	if s.Activation == "" {
		return "tanh"
	}
	return s.Activation
}

// readCheckpoint returns nil when path is empty or missing, and refuses a
// checkpoint written with other settings.
func readCheckpoint(path string, s settings) (*checkpoint, error) {
	if path == "" {
		return nil, nil
	}
	b, err := os.ReadFile(path)
	if errors.Is(err, os.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	var c checkpoint
	if err := json.Unmarshal(b, &c); err != nil {
		return nil, fmt.Errorf("checkpoint %s: %w", path, err)
	}
	want, got := s, c.Settings
	// Workers only changes how a batch's gradients are scheduled, GPU only
	// where the core runs, EvalFinalOnly only which epochs are scored, and
	// neither the data directory nor EvalFinalOnly is recorded.
	want.Workers, got.Workers, want.DataDir = 0, 0, ""
	want.GPU, got.GPU = false, false
	want.EvalFinalOnly = false
	if got != want {
		return nil, fmt.Errorf("checkpoint %s was written with settings %+v, not %+v", path, c.Settings, s)
	}
	if c.Epochs < 1 || c.Epochs > s.Epochs {
		return nil, fmt.Errorf("checkpoint %s records %d epochs", path, c.Epochs)
	}
	// A run scoring every epoch records one accuracy per epoch. A final-only
	// run records none until its last epoch and then one, so only a final-only
	// run may resume from such a checkpoint: an every-epoch run would be left
	// with a curve missing the unscored epochs.
	scored := len(c.EpochAccuracy)
	finalOnly := (scored == 0 && c.Epochs < s.Epochs) || (scored == 1 && c.Epochs == s.Epochs)
	if scored != c.Epochs && !(s.EvalFinalOnly && finalOnly) {
		return nil, fmt.Errorf("checkpoint %s records %d epochs but scores %d of them", path, c.Epochs, scored)
	}
	return &c, nil
}

// writeAtomic replaces path through a synced temporary file and a rename, so a
// crash leaves either the previous checkpoint or the new one.
func writeAtomic(path string, v any) error {
	b, err := json.Marshal(v)
	if err != nil {
		return err
	}
	tmp := path + ".tmp"
	f, err := os.Create(tmp)
	if err != nil {
		return err
	}
	if _, err := f.Write(b); err != nil {
		f.Close()
		return err
	}
	if err := f.Sync(); err != nil {
		f.Close()
		return err
	}
	if err := f.Close(); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}

func writeNew(path string, v any) error {
	b, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return err
	}
	f, err := os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o644)
	if err != nil {
		return err
	}
	if _, err := f.Write(append(b, '\n')); err != nil {
		f.Close()
		return err
	}
	return f.Close()
}

// readData reads the first limit sequences of a split: "train", "valid" or
// "test". Without --seq it reads the KMNIST IDX files ("test" is t10k);
// with --seq it reads <split>.seq and records its frame width and class
// count in s.
func readData(s *settings, split string, limit int) ([][][]float64, []int, error) {
	if !s.Seq {
		if split == "test" {
			split = "t10k"
		}
		return readSplit(s.DataDir, split, limit, s.columns())
	}
	xs, ys, width, n, err := readSeq(filepath.Join(s.DataDir, split+".seq"), limit, s.columns())
	if err != nil {
		return nil, nil, err
	}
	if (s.Width != 0 && s.Width != width) || (s.Classes != 0 && s.Classes != n) {
		return nil, nil, fmt.Errorf("%s.seq has %d values per frame and %d classes, the other splits %d and %d", split, width, n, s.Width, s.Classes)
	}
	s.Width, s.Classes = width, n
	return xs, ys, nil
}

// validation reads the validation split: valid.seq with --seq, otherwise
// the last ValCount training images.
func validation(s *settings) ([][][]float64, []int, error) {
	if s.Seq {
		return readData(s, "valid", math.MaxInt)
	}
	trainX, trainY, err := readData(s, "train", s.TrainCount)
	if err != nil {
		return nil, nil, err
	}
	_, valX, _, valY, err := holdOut(trainX, trainY, s.ValCount)
	return valX, valY, err
}

// seqShape returns a COIMSEQ1 file's frame width and class count.
func seqShape(path string) (width, classes int, err error) {
	f, err := os.Open(path)
	if err != nil {
		return 0, 0, err
	}
	defer f.Close()
	h, err := seqHeader(f, path)
	if err != nil {
		return 0, 0, err
	}
	return int(h[2]), int(h[3]), nil
}

func seqHeader(r io.Reader, path string) ([4]uint32, error) {
	var magic [8]byte
	var h [4]uint32
	if _, err := io.ReadFull(r, magic[:]); err != nil || string(magic[:]) != "COIMSEQ1" {
		return h, fmt.Errorf("%s is not a COIMSEQ1 file", path)
	}
	if err := binary.Read(r, binary.LittleEndian, &h); err != nil {
		return h, fmt.Errorf("%s: %w", path, err)
	}
	return h, nil
}

// readSeq32 is readSeq keeping the values as float32 in one block; every
// step of every sequence is a view into it.
func readSeq32(path string, limit, cols int) (xs [][][]float32, ys []int, err error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, nil, err
	}
	defer f.Close()
	h, err := seqHeader(f, path)
	if err != nil {
		return nil, nil, err
	}
	count, steps, width, classes := int(h[0]), int(h[1]), int(h[2]), int(h[3])
	if steps == 0 || width == 0 || classes == 0 || steps%cols != 0 {
		return nil, nil, fmt.Errorf("%s: %d steps of %d values into %d classes; --cols %d must divide the steps", path, steps, width, classes, cols)
	}
	labels := make([]int32, count)
	if err := binary.Read(f, binary.LittleEndian, labels); err != nil {
		return nil, nil, fmt.Errorf("%s labels: %w", path, err)
	}
	n := min(limit, count)
	// Read one sequence at a time: binary.Read of the whole block would
	// stage it in a byte buffer of the same size.
	block := make([]float32, n*steps*width)
	r := bufio.NewReaderSize(f, 1<<20)
	for i := range n {
		if err := binary.Read(r, binary.LittleEndian, block[i*steps*width:(i+1)*steps*width]); err != nil {
			return nil, nil, fmt.Errorf("%s sequence %d: %w", path, i, err)
		}
	}
	xs, ys = make([][][]float32, n), make([]int, n)
	step := width * cols
	for i := range n {
		if labels[i] < 0 || int(labels[i]) >= classes {
			return nil, nil, fmt.Errorf("%s: label %d of sequence %d is outside [0, %d)", path, labels[i], i, classes)
		}
		seq := block[i*steps*width : (i+1)*steps*width]
		xs[i] = make([][]float32, steps/cols)
		for t := range xs[i] {
			xs[i][t] = seq[t*step : (t+1)*step : (t+1)*step]
		}
		ys[i] = int(labels[i])
	}
	return xs, ys, nil
}

// readSeq reads the first limit sequences of a COIMSEQ1 file (written by
// scripts/kws/prepare.py): the magic "COIMSEQ1", little-endian uint32
// count, steps, width and classes, int32 labels[count], then float32
// features[count][steps][width]. Step t of a returned sequence holds frames
// t*cols..t*cols+cols-1 one after another, so cols must divide steps.
func readSeq(path string, limit, cols int) (xs [][][]float64, ys []int, width, classes int, err error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, nil, 0, 0, err
	}
	defer f.Close()
	h, err := seqHeader(f, path)
	if err != nil {
		return nil, nil, 0, 0, err
	}
	count, steps, width, classes := int(h[0]), int(h[1]), int(h[2]), int(h[3])
	if steps == 0 || width == 0 || classes == 0 || steps%cols != 0 {
		return nil, nil, 0, 0, fmt.Errorf("%s: %d steps of %d values into %d classes; --cols %d must divide the steps", path, steps, width, classes, cols)
	}
	labels := make([]int32, count)
	if err := binary.Read(f, binary.LittleEndian, labels); err != nil {
		return nil, nil, 0, 0, fmt.Errorf("%s labels: %w", path, err)
	}
	n := min(limit, count)
	r := bufio.NewReaderSize(f, 1<<20)
	frame := make([]float32, steps*width)
	xs, ys = make([][][]float64, n), make([]int, n)
	for i := range n {
		if err := binary.Read(r, binary.LittleEndian, frame); err != nil {
			return nil, nil, 0, 0, fmt.Errorf("%s sequence %d: %w", path, i, err)
		}
		if labels[i] < 0 || int(labels[i]) >= classes {
			return nil, nil, 0, 0, fmt.Errorf("%s: label %d of sequence %d is outside [0, %d)", path, labels[i], i, classes)
		}
		xs[i] = make([][]float64, steps/cols)
		for t := range xs[i] {
			v := make([]float64, width*cols)
			for j := range v {
				v[j] = float64(frame[t*width*cols+j])
			}
			xs[i][t] = v
		}
		ys[i] = int(labels[i])
	}
	return xs, ys, width, classes, nil
}

// holdOut splits the last n images off as the validation split. The
// official train split is not ordered by class, so its tail is a fair sample.
func holdOut(xs [][][]float64, ys []int, n int) (trainX, valX [][][]float64, trainY, valY []int, err error) {
	if n < 0 || n >= len(xs) {
		return nil, nil, nil, nil, fmt.Errorf("--val-count %d must be in [0, %d)", n, len(xs))
	}
	k := len(xs) - n
	return xs[:k], xs[k:], ys[:k], ys[k:], nil
}

// readSplit reads the first limit images of a split as [column][row] pixel
// sequences scaled to [0, 1], with their labels.
// readSplit returns each image as 28/cols steps; step t holds columns
// t*cols..t*cols+cols-1, each top to bottom.
func readSplit(dir, split string, limit, cols int) ([][][]float64, []int, error) {
	labels, err := readIDX(filepath.Join(dir, split+"-labels-idx1-ubyte.gz"), 8)
	if err != nil {
		return nil, nil, err
	}
	pixels, err := readIDX(filepath.Join(dir, split+"-images-idx3-ubyte.gz"), 16)
	if err != nil {
		return nil, nil, err
	}
	count := min(limit, len(labels))
	if len(pixels) < count*side*side {
		return nil, nil, fmt.Errorf("%s images are shorter than %d labels", split, count)
	}
	xs := make([][][]float64, count)
	ys := make([]int, count)
	for i := range xs {
		img := pixels[i*side*side : (i+1)*side*side]
		xs[i] = make([][]float64, side/cols)
		for t := range xs[i] {
			xs[i][t] = make([]float64, side*cols)
			for c := range cols {
				col := t*cols + c
				for row := 0; row < side; row++ {
					xs[i][t][c*side+row] = float64(img[row*side+col]) / 255
				}
			}
		}
		ys[i] = int(labels[i])
	}
	return xs, ys, nil
}

func readIDX(path string, header int) ([]byte, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	gz, err := gzip.NewReader(f)
	if err != nil {
		return nil, err
	}
	defer gz.Close()
	b, err := io.ReadAll(io.LimitReader(gz, 64<<20))
	if err != nil {
		return nil, err
	}
	if len(b) < header || binary.BigEndian.Uint32(b[:4])>>8 != 0x08 {
		return nil, fmt.Errorf("%s is not an unsigned-byte IDX file", path)
	}
	return b[header:], nil
}

// addSelfLoops appends an edge from every node to itself, after the given
// edges and in node order, skipping nodes that already have one.
func addSelfLoops(nodes int, sources, targets []int) ([]int, []int) {
	has := make([]bool, nodes)
	for e, src := range sources {
		if src == targets[e] {
			has[src] = true
		}
	}
	for i := range nodes {
		if !has[i] {
			sources, targets = append(sources, i), append(targets, i)
		}
	}
	return sources, targets
}

// parseTauHops reads --tau-hops: positive taus for 0, 1, 2, ... hops.
func parseTauHops(list string) ([]float64, error) {
	var taus []float64
	for _, f := range strings.Split(list, ",") {
		v, err := strconv.ParseFloat(strings.TrimSpace(f), 64)
		if err != nil || !(v > 0) || math.IsInf(v, 0) {
			return nil, fmt.Errorf("--tau-hops takes positive comma-separated taus, not %q", list)
		}
		taus = append(taus, v)
	}
	return taus, nil
}

// hopDistances is each node's directed hop distance from the nearest input
// node along the edges (0 for an input node), or -1 when none reaches it.
func hopDistances(nodes int, sources, targets, inputs []int) []int {
	out := make([][]int, nodes)
	for e, src := range sources {
		out[src] = append(out[src], targets[e])
	}
	dist := make([]int, nodes)
	for i := range dist {
		dist[i] = -1
	}
	queue := make([]int, 0, nodes)
	for _, i := range inputs {
		if dist[i] < 0 {
			dist[i] = 0
			queue = append(queue, i)
		}
	}
	for len(queue) > 0 {
		n := queue[0]
		queue = queue[1:]
		for _, m := range out[n] {
			if dist[m] < 0 {
				dist[m] = dist[n] + 1
				queue = append(queue, m)
			}
		}
	}
	return dist
}
