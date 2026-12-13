function model = trainMLP(Z, y, subjects, options, forceCustom)
%TRAINMLP Train the experiment's binary MLP on one-dimensional LDA scores.
%   Options the project's fitMLP supports (tanh, BCE, SGD with momentum,
%   constant rate, Glorot initialization, one network, no early stopping)
%   are delegated to fitMLP unchanged. Everything else uses the isolated
%   trainer below; the project's MLP is never modified. FORCECUSTOM (false)
%   routes even compatible options through the isolated trainer for tests.
arguments
    Z (:, 1) double
    y (:, 1) double
    subjects
    options (1, 1) struct
    forceCustom (1, 1) logical = false
end
validate(options);
if isProjectCompatible(options) && ~forceCustom
    member = fitMLP(Z, y, struct('HiddenLayerSizes', options.HiddenLayerSizes, ...
        'Activation', "tanh", 'LearningRate', options.LearningRate, 'Momentum', options.Momentum, ...
        'MaxEpochs', options.MaxEpochs, 'BatchSize', options.BatchSize, ...
        'L2Regularization', options.L2Regularization, 'Standardize', true, ...
        'RandomSeed', options.RandomSeed));
    model = struct('Implementation', "project-fitMLP", 'Members', {{member}}, ...
        'Options', options, 'NumClassifierParameters', member.NumClassifierParameters, ...
        'NumNormalizationParameters', member.NumNormalizationParameters, ...
        'TrainingLossHistory', member.TrainingLossHistory, 'ValidationLossHistory', [], ...
        'EpochsCompleted', member.EpochsCompleted, 'BestEpoch', NaN, 'NumFitSamples', numel(y));
    return
end

mu = mean(Z);
sigma = std(Z);
if ~(sigma > 0) || ~isfinite(sigma)
    sigma = 1;
end
Zs = (Z - mu) / sigma;
fit = (1:numel(y)).';
held = zeros(0, 1);
if options.EarlyStopping
    if isempty(subjects)
        folds = createFolds(y, [], struct('NumFolds', options.ValidationFolds, ...
            'RandomSeed', options.RandomSeed, 'GroupBySubject', false));
    else
        folds = createFolds(y, subjects, struct('NumFolds', options.ValidationFolds, ...
            'RandomSeed', options.RandomSeed, 'GroupBySubject', true));
    end
    fit = folds(1).TrainIndices;
    held = folds(1).ValidationIndices;
end
layers = [1 double(options.HiddenLayerSizes(:).') 1];
members = cell(1, options.EnsembleSize);
for m = 1:options.EnsembleSize
    members{m} = trainMember(Zs(fit), y(fit), Zs(held), y(held), layers, options, ...
        options.RandomSeed + m - 1);
end
counts = sum((layers(1:end-1) + 1) .* layers(2:end));
first = members{1};
model = struct('Implementation', "custom", 'Members', {members}, 'Options', options, ...
    'Mean', mu, 'Scale', sigma, 'LayerSizes', layers, ...
    'NumClassifierParameters', counts * options.EnsembleSize, 'NumNormalizationParameters', 2, ...
    'TrainingLossHistory', first.TrainingLossHistory, 'ValidationLossHistory', first.ValidationLossHistory, ...
    'EpochsCompleted', first.EpochsCompleted, 'BestEpoch', first.BestEpoch, 'NumFitSamples', numel(fit));
end

function member = trainMember(Z, y, Zval, yval, layers, options, seed)
stream = RandStream('mt19937ar', 'Seed', seed);
[W, b] = initialize(layers, stream, options.Initialization);
L = numel(W);
s1W = cellfun(@(w) zeros(size(w)), W, 'UniformOutput', false);
s1b = cellfun(@(v) zeros(size(v)), b, 'UniformOutput', false);
s2W = s1W;
s2b = s1b;
N = numel(y);
batchSize = min(options.BatchSize, N);
lambda = options.L2Regularization;
history = NaN(options.MaxEpochs + 1, 1);
validation = NaN(options.MaxEpochs + 1, 1);
history(1) = optlda.mlpObjective(Z, y, W, b, options.Activation, options.Loss, lambda);
early = options.EarlyStopping && ~isempty(yval);
best = struct('Loss', Inf, 'W', {W}, 'b', {b}, 'Epoch', 0);
if early
    validation(1) = optlda.mlpObjective(Zval, yval, W, b, options.Activation, options.Loss, 0);
    best.Loss = validation(1);
end
step = 0;
wait = 0;
completed = options.MaxEpochs;
for epoch = 1:options.MaxEpochs
    rate = options.LearningRate;
    if options.LRSchedule == "cosine"
        rate = rate * 0.5 * (1 + cos(pi * (epoch - 1) / options.MaxEpochs));
    end
    order = randperm(stream, N);
    for first = 1:batchSize:N
        batch = order(first:min(first + batchSize - 1, N));
        [~, gW, gb] = optlda.mlpObjective(Z(batch), y(batch), W, b, options.Activation, options.Loss, lambda);
        step = step + 1;
        for l = 1:L
            if options.Optimizer == "adam"
                [W{l}, s1W{l}, s2W{l}] = adam(W{l}, gW{l}, s1W{l}, s2W{l}, rate, step);
                [b{l}, s1b{l}, s2b{l}] = adam(b{l}, gb{l}, s1b{l}, s2b{l}, rate, step);
            else
                s1W{l} = options.Momentum * s1W{l} - rate * gW{l};
                s1b{l} = options.Momentum * s1b{l} - rate * gb{l};
                W{l} = W{l} + s1W{l};
                b{l} = b{l} + s1b{l};
            end
            if any(~isfinite(W{l}), 'all') || any(~isfinite(b{l}), 'all')
                error('optlda:NumericalRange', 'An MLP update exceeded the double precision range.');
            end
        end
    end
    history(epoch + 1) = optlda.mlpObjective(Z, y, W, b, options.Activation, options.Loss, lambda);
    if early
        validation(epoch + 1) = optlda.mlpObjective(Zval, yval, W, b, options.Activation, options.Loss, 0);
        if validation(epoch + 1) < best.Loss - 1e-9
            best = struct('Loss', validation(epoch + 1), 'W', {W}, 'b', {b}, 'Epoch', epoch);
            wait = 0;
        else
            wait = wait + 1;
        end
        if wait >= options.Patience
            completed = epoch;
            break
        end
    end
end
bestEpoch = NaN;
if early
    W = best.W;
    b = best.b;
    bestEpoch = best.Epoch;
end
member = struct('Weights', {W}, 'Biases', {b}, 'Seed', seed, ...
    'TrainingLossHistory', history(1:completed + 1), ...
    'ValidationLossHistory', validation(1:completed + 1), ...
    'EpochsCompleted', completed, 'BestEpoch', bestEpoch);
end

function [p, m, v] = adam(p, g, m, v, rate, step)
beta1 = 0.9;
beta2 = 0.999;
m = beta1 * m + (1 - beta1) * g;
v = beta2 * v + (1 - beta2) * g .^ 2;
p = p - rate * (m / (1 - beta1 ^ step)) ./ (sqrt(v / (1 - beta2 ^ step)) + 1e-8);
end

function [W, b] = initialize(layers, stream, scheme)
W = cell(1, numel(layers) - 1);
b = cell(size(W));
for l = 1:numel(W)
    fanIn = layers(l);
    fanOut = layers(l + 1);
    if scheme == "he"
        limit = sqrt(6 / fanIn);
    else
        limit = sqrt(6 / (fanIn + fanOut));
    end
    W{l} = (2 * rand(stream, fanIn, fanOut) - 1) * limit;
    b{l} = zeros(1, fanOut);
end
end

function tf = isProjectCompatible(o)
tf = o.Activation == "tanh" && o.Loss == "bce" && o.Optimizer == "sgdm" && ...
    o.LRSchedule == "constant" && ~o.EarlyStopping && o.Initialization == "glorot" && ...
    o.EnsembleSize == 1;
end

function validate(o)
assert(ismember(o.Activation, ["tanh", "relu", "leakyrelu", "sigmoid"]), 'optlda:InvalidConfig', 'Unknown Activation.');
assert(ismember(o.Loss, ["bce", "mse"]), 'optlda:InvalidConfig', 'Unknown Loss.');
assert(ismember(o.Optimizer, ["sgdm", "adam"]), 'optlda:InvalidConfig', 'Unknown Optimizer.');
assert(ismember(o.LRSchedule, ["constant", "cosine"]), 'optlda:InvalidConfig', 'Unknown LRSchedule.');
assert(ismember(o.Initialization, ["glorot", "he"]), 'optlda:InvalidConfig', 'Unknown Initialization.');
assert(islogical(o.EarlyStopping) && isscalar(o.EarlyStopping), 'optlda:InvalidConfig', 'EarlyStopping must be logical.');
assert(o.LearningRate > 0 && o.Momentum >= 0 && o.Momentum < 1 && o.BatchSize >= 1 && ...
    o.MaxEpochs >= 1 && o.L2Regularization >= 0 && o.EnsembleSize >= 1 && o.Patience >= 1, ...
    'optlda:InvalidConfig', 'Numeric MLP options are out of range.');
end
