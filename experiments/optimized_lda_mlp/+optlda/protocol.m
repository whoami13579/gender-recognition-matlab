function spec = protocol(budget)
%PROTOCOL Pre-registered search space, selection rule and ablations.
%   The protocol is fixed before any outer-fold result exists. Every run
%   writes it to configuration/protocol.json with a SHA-256 checksum.
%   BUDGET is "full" (default) or "smoke" (a reduced search for checks).
arguments
    budget (1,1) string {mustBeMember(budget, ["full", "smoke"])} = "full"
end
original = optlda.originalConfig();
spec = struct('SchemaVersion', 1, 'Budget', budget, 'Original', original);
spec.OuterPartition = struct('NumFolds', 5, 'RandomSeed', 42, 'GroupBySubject', true);
spec.InnerPartition = struct('NumFolds', 4, 'RandomSeed', 42, 'GroupBySubject', true);
spec.SelectionRule = "Stage-wise greedy search on training-only inner folds. Within a stage, " + ...
    "candidates are ranked by (1) most pooled inner out-of-fold correct predictions at the " + ...
    "stage's decision rule, (2) lowest standard deviation of inner-fold accuracy, (3) highest " + ...
    "mean inner-fold AUC, (4) fewest trainable classifier parameters, (5) earliest candidate. " + ...
    "Ties use an absolute tolerance of 1e-12. The incumbent is always the first candidate.";
spec.ThresholdRule = "Each threshold rule is scored on the inner folds by cross-fitting: the " + ...
    "threshold for inner fold k is chosen from the pooled out-of-fold scores of the other " + ...
    "inner folds. The rule with the most correct predictions wins (ties as above; the 0.5 " + ...
    "default is first). The frozen threshold applies that rule to all inner out-of-fold scores. " + ...
    "Within a rule, ties prefer the threshold closest to probability 0.5, then the lower one.";

% Stage 1: deterministic per-image preprocessing (no fitted parameters).
prep = {struct(), ...
    struct('ImageSize', [32 32]), struct('ImageSize', [48 48]), ...
    struct('CropFraction', 0.8), struct('CropFraction', 0.6), struct('Mask', "ellipse"), ...
    struct('Photometric', "zscore"), struct('Photometric', "histeq"), ...
    struct('Photometric', "clahe"), struct('Photometric', "tantriggs"), ...
    struct('CropFraction', 0.8, 'Photometric', "zscore")};
prepCandidates = cellfun(@(p) struct('Preprocessing', p), prep, 'UniformOutput', false);

% Stage 2: training-fitted feature scaling and Fisher ridge strength.
ridges = [1e-2 1e-3 1e-1 1 10 100 1000];
ldaCandidates = {};
for normalization = ["none", "pixel-zscore"]
    for ridge = ridges
        ldaCandidates{end + 1} = struct('FeatureNormalization', normalization, ...
            'LDA', struct('Regularization', ridge)); %#ok<AGROW>
    end
end

% Stage 3: which one-dimensional LDA scores the MLP is trained on.
fitCandidates = {struct(), struct('FeatureFitting', struct('Mode', "cross-fitted"))};

% Stage 4: a seeded random sample of MLP hyperparameters.
numMLP = 40;
if budget == "smoke"
    numMLP = 3;
end
mlpCandidates = [{struct()}, sampleMLP(numMLP, 2050)];

% Stage 5: one-factor-at-a-time training improvements from the incumbent.
trainCandidates = {struct(), ...
    struct('MLP', struct('EarlyStopping', true)), ...
    struct('MLP', struct('LRSchedule', "cosine")), ...
    struct('MLP', struct('Optimizer', "adam")), ...
    struct('MLP', struct('Initialization', "he")), ...
    struct('MLP', struct('EnsembleSize', 5))};

% Stage 6: decision threshold rule (probability space, female positive).
thresholdCandidates = cellfun(@(r) struct('Threshold', struct('Rule', r)), ...
    {"default", "accuracy", "balanced-accuracy", "youden"}, 'UniformOutput', false);

if budget == "smoke"
    prepCandidates = prepCandidates([1 7]);
    ldaCandidates = ldaCandidates([1 4]);
    trainCandidates = trainCandidates([1 2]);
end
spec.Stages = struct('Name', {"preprocessing", "lda", "feature-fitting", "mlp", "training", "threshold"}, ...
    'Candidates', {prepCandidates, ldaCandidates, fitCandidates, mlpCandidates, trainCandidates, thresholdCandidates});
spec.Ablations = struct( ...
    'Name', {"original", "threshold", "lda", "preprocessing", "mlp", "training", "combined"}, ...
    'Stages', {strings(1, 0), "threshold", "lda", "preprocessing", "mlp", ...
    ["feature-fitting", "training"], ["preprocessing", "lda", "feature-fitting", "mlp", "training", "threshold"]}, ...
    'Description', {"Project default LDA + MLP, threshold 0.5, no search", ...
    "Threshold rule only", "Feature scaling and Fisher ridge only", "Image preprocessing only", ...
    "MLP hyperparameters only", "Cross-fitted LDA features and training improvements only", ...
    "All six stages in order"});
spec.Statistics = struct('BootstrapReplicates', 10000, 'BootstrapSeed', 7, 'Confidence', 0.95);
spec.StabilitySeeds = [42 1 2 3 4];
end

function candidates = sampleMLP(count, seed)
% The space follows the issue's suggested ranges. Draws are without
% replacement over the full Cartesian grid to avoid duplicates.
hidden = {4, 8, 16, 32, 64, [8 4], [16 8], [32 16]};
rates = [0.001 0.005 0.01 0.02 0.05];
momenta = [0 0.5 0.9 0.95];
batches = [8 16 32 64];
epochs = [100 300 500 1000];
l2 = [0 1e-5 1e-4 1e-3 1e-2];
activations = ["tanh", "relu", "leakyrelu", "sigmoid"];
losses = ["bce", "mse"];
sizes = [numel(hidden), numel(rates), numel(momenta), numel(batches), numel(epochs), ...
    numel(l2), numel(activations), numel(losses)];
stream = RandStream('mt19937ar', 'Seed', seed);
picks = randperm(stream, prod(sizes), count);
candidates = cell(1, count);
for k = 1:count
    idx = cell(1, numel(sizes));
    [idx{:}] = ind2sub(sizes, picks(k));
    candidates{k} = struct('MLP', struct('HiddenLayerSizes', hidden{idx{1}}, ...
        'LearningRate', rates(idx{2}), 'Momentum', momenta(idx{3}), 'BatchSize', batches(idx{4}), ...
        'MaxEpochs', epochs(idx{5}), 'L2Regularization', l2(idx{6}), ...
        'Activation', activations(idx{7}), 'Loss', losses(idx{8})));
end
end
