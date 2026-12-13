function runDirectory = runOptimization(trainingPath, outputRoot, options)
%RUNOPTIMIZATION Training-only optimization, nested evaluation and freezing.
%   No test folder is read here. Steps: provenance and protocol, Stage A
%   reproduction of the project LDA + MLP, nested CV of every ablation,
%   final selection on all training images, freezing, seed stability, cost
%   benchmarks, reports and figures. Pass RunDirectory to resume.
arguments
    trainingPath (1, 1) string
    outputRoot (1, 1) string
    options.Budget (1, 1) string = "full"
    options.Ablations (1, :) string = strings(1, 0)
    options.RunDirectory (1, 1) string = ""
    options.Progress = @(message) fprintf('%s\n', message)
    options.ShowFigures (1, 1) logical = false
    options.Synthetic (1, 1) logical = false
end
progress = @(message) options.Progress(sprintf('[%s] %s', ...
    string(datetime('now', 'Format', 'HH:mm:ss')), message));
spec = optlda.protocol(options.Budget);
if isempty(options.Ablations)
    options.Ablations = [spec.Ablations.Name];
end
assert(ismember("combined", options.Ablations), 'optlda:InvalidConfig', ...
    'The combined procedure is required because it defines the final model.');
runDirectory = options.RunDirectory;
if strlength(runDirectory) == 0
    runDirectory = optlda.newRunDirectory(outputRoot);
end
folders = optlda.runFolders(runDirectory);
diary(fullfile(folders.logs, "matlab.log"));
cleanup = onCleanup(@() diary('off'));
progress("Run directory: " + runDirectory);

% Provenance and pre-registered protocol (written before any CV result).
protocolPath = fullfile(folders.configuration, "protocol.json");
if isfile(protocolPath)
    saved = jsondecode(fileread(protocolPath));
    assert(string(saved.Budget) == options.Budget, 'optlda:ProtocolMismatch', ...
        'The resumed run used a different budget.');
    assert(finalInternal.checksum(spec, false) == string(saved.ProtocolSHA256), ...
        'optlda:ProtocolMismatch', 'The protocol changed since this run started.');
else
    record = struct('Budget', spec.Budget, 'ProtocolSHA256', finalInternal.checksum(spec, false), ...
        'WrittenUTC', utcNow(), 'Provenance', optlda.provenance(), 'Protocol', spec);
    finalInternal.writeJSON(protocolPath, record);
end

[images, y, subjects, samples] = loadDataset(trainingPath);
store = optlda.featureStore(images);
training = struct('NumImages', numel(y), 'ClassCounts', [nnz(y == 0) nnz(y == 1)], ...
    'NumSubjects', numel(unique(subjects)), ...
    'DecodedSHA256', fingerprintDecodedDataset(images, samples), 'Synthetic', options.Synthetic);
trainingRecord = fullfile(folders.configuration, "training-dataset.json");
if isfile(trainingRecord)
    saved = jsondecode(fileread(trainingRecord));
    assert(string(saved.DecodedSHA256) == training.DecodedSHA256, 'optlda:TrainingDataChanged', ...
        'The training images differ from those this run started with.');
else
    finalInternal.writeJSON(trainingRecord, training);
end
progress(sprintf('Training images: %d (male %d, female %d), subjects %d', training.NumImages, ...
    training.ClassCounts(1), training.ClassCounts(2), training.NumSubjects));

% Stage A: the wrapper must reproduce the project's LDA + MLP exactly.
reproductionPath = fullfile(folders.crossValidation, "stage-a-reproduction.mat");
if ~isfile(reproductionPath)
    progress("Stage A: reproducing the project LDA + MLP on the outer folds");
    reproduction = optlda.reproduceOriginal(images, store, y, subjects, spec);
    save(reproductionPath, 'reproduction');
end
load(reproductionPath, 'reproduction');
progress(sprintf('Stage A: max |logit difference| = %.3g (%s)', reproduction.MaxAbsLogitDifference, ...
    string(reproduction.Identical)));

% Nested CV of every requested ablation of the optimization procedure.
ablations = struct([]);
for name = options.Ablations
    path = fullfile(folders.ablation, name + ".mat");
    if ~isfile(path)
        ablation = spec.Ablations([spec.Ablations.Name] == name);
        assert(isscalar(ablation), 'optlda:InvalidConfig', 'Unknown ablation "%s".', name);
        started = tic;
        result = optlda.nestedCV(store, y, subjects, spec, ablation, ...
            CheckpointDirectory=folders.checkpoints, Progress=progress);
        result.Seconds = toc(started);
        save(path, 'result', '-v7.3');
    end
    loaded = load(path, 'result');
    ablations = [ablations; loaded.result]; %#ok<AGROW>
    progress(sprintf('Nested CV %-13s accuracy %.4f (SD %.4f), AUC %.4f', name, ...
        loaded.result.MeanAccuracy, loaded.result.StdAccuracy, loaded.result.MeanAUC));
end

% Final selection on all training images, then freeze before any testing.
finalPath = fullfile(folders.finalModel, "model.mat");
if ~isfile(finalPath)
    progress("Final selection on all training images (4 subject-grouped folds, seed 42)");
    combined = spec.Ablations([spec.Ablations.Name] == "combined");
    inner = createFolds(y, subjects, spec.InnerPartition);
    selection = optlda.innerSearch(store, y, subjects, (1:numel(y)).', inner, spec, combined.Stages, progress);
    save(fullfile(folders.search, "final-search.mat"), 'selection', 'inner');
    X = optlda.storeFeatures(store, selection.SelectedConfiguration.Preprocessing);
    model = optlda.fitModel(X, y, subjects, selection.SelectedConfiguration, selection.ThresholdLogit);
    model.TrainingDecodedSHA256 = training.DecodedSHA256;
    model.FrozenUTC = utcNow();
    save(finalPath, 'model');
    frozen = struct('SchemaVersion', 1, 'Method', "optimized-lda-mlp", 'FrozenUTC', model.FrozenUTC, ...
        'ModelSHA256', finalInternal.checksum(finalPath, true), ...
        'ProtocolSHA256', finalInternal.checksum(spec, false), ...
        'TrainingDecodedSHA256', training.DecodedSHA256, 'TrainingSamples', numel(y), ...
        'Configuration', model.Configuration, 'ThresholdRule', selection.ThresholdRule, ...
        'ThresholdLogit', model.ThresholdLogit, 'ThresholdProbability', model.ThresholdProbability, ...
        'DecisionRule', "female if logit > ThresholdLogit", 'PositiveClass', 1, ...
        'Parameters', model.Parameters, 'Provenance', optlda.provenance(), ...
        'TestDataUsed', false);
    finalInternal.writeJSON(fullfile(folders.finalModel, "frozen-configuration.json"), frozen);
end
load(finalPath, 'model');
load(fullfile(folders.search, "final-search.mat"), 'selection');
progress("Frozen configuration: " + optlda.describeConfig(model.Configuration));

% Seed stability and the selection-biased fixed-configuration reference.
stabilityPath = fullfile(folders.crossValidation, "fixed-and-stability.mat");
if ~isfile(stabilityPath)
    progress("Fixed-configuration CV and seed stability");
    stability = optlda.seedStability(store, y, subjects, spec, model.Configuration);
    save(stabilityPath, 'stability');
end
load(stabilityPath, 'stability');

% Computational cost from raw images (same process, same machine).
costPath = fullfile(folders.finalModel, "cost.mat");
if ~isfile(costPath)
    progress("Benchmarking fit and inference cost from raw images");
    cost = optlda.benchmarkCost(images, y, subjects, model.Configuration, model.ThresholdLogit);
    save(costPath, 'cost');
end
load(costPath, 'cost');

results = optlda.collectResults(spec, training, reproduction, ablations, selection, model, stability, cost, y, subjects);
save(fullfile(folders.reports, "results.mat"), 'results');
optlda.writeReports(runDirectory);
optlda.makeFigures(runDirectory, ShowFigures=options.ShowFigures);
progress("Done. Reports: " + folders.reports);
end

function value = utcNow
value = string(datetime('now', 'TimeZone', 'UTC', 'Format', 'yyyy-MM-dd''T''HH:mm:ss.SSS''Z'''));
end
