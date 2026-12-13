function outputDirectory = testFrozen(runDirectory, testingPath, options)
%TESTFROZEN Evaluate the frozen optimized model on a labeled local folder.
%   Requires a frozen, checksum-verified model. Nothing here feeds back
%   into selection: the configuration and threshold are read-only. When
%   ReferenceRun names a verified project final-evaluation bundle, its four
%   frozen pipelines are evaluated on the same images in the same process.
arguments
    runDirectory (1, 1) string
    testingPath (1, 1) string
    options.EvaluationMode (1, 1) string {mustBeMember(options.EvaluationMode, ["general", "retrospective", "official"])} = "general"
    options.Label (1, 1) string = ""
    options.ReferenceRun (1, 1) string = ""
    options.TrainingPath (1, 1) string = ""
    options.ShowFigures (1, 1) logical = false
end
folders = optlda.runFolders(runDirectory);
frozenPath = fullfile(folders.finalModel, "frozen-configuration.json");
modelPath = fullfile(folders.finalModel, "model.mat");
if ~isfile(frozenPath) || ~isfile(modelPath)
    error('optlda:ModelNotFrozen', 'Freeze the final model (run the optimization) before testing.');
end
frozen = jsondecode(fileread(frozenPath));
if finalInternal.checksum(modelPath, true) ~= string(frozen.ModelSHA256)
    error('optlda:FrozenModelChanged', 'The frozen model file does not match its recorded checksum.');
end
load(modelPath, 'model');
label = options.Label;
if strlength(label) == 0
    [~, label] = fileparts(testingPath);
end
testedUTC = string(datetime('now', 'TimeZone', 'UTC', 'Format', 'yyyy-MM-dd''T''HH:mm:ss.SSS''Z'''));
assert(testedUTC > string(frozen.FrozenUTC), 'optlda:TestBeforeFreeze', 'Testing must follow freezing.');

[images, y, subjects, info] = optlda.loadLabeledFolder(testingPath);
eligibility = struct('Mode', options.EvaluationMode, 'Official', false, 'Reason', "");
if options.EvaluationMode == "official"
    if ~(isequal(info.ClassCounts, [50 50]) && isequal(info.Formats, ".png"))
        error('optlda:OfficialIneligible', ['Official testing requires the course holdout ' ...
            '(50 labeled PNG images per class); this folder does not qualify.']);
    end
    eligibility.Official = true;
end
overlap = struct([]);
if strlength(options.TrainingPath) > 0
    audit = optlda.auditDatasets([options.TrainingPath, testingPath], ["training", label]);
    overlap = audit.Pairs;
end

methods = struct('Name', {}, 'Labels', {}, 'Scores', {}, 'Timing', {}, 'Parameters', {});
bench = struct('WarmupRuns', 1, 'NumRepeats', 3, 'BatchSize', numel(images));
[timing, yPred, logits] = benchmarkOperation(@() optlda.predictImages(model, images), bench);
methods(end + 1) = struct('Name', "optimized-lda-mlp", 'Labels', yPred, 'Scores', logits, ...
    'Timing', timing, 'Parameters', model.Parameters);
reference = struct('Run', options.ReferenceRun, 'ManifestSHA256', "");
if strlength(options.ReferenceRun) > 0
    pipelines = loadFinalModels(options.ReferenceRun);
    reference.ManifestSHA256 = finalInternal.checksum(fullfile(options.ReferenceRun, "model-manifest.json"), true);
    for p = 1:numel(pipelines)
        pipeline = pipelines(p);
        [timing, labels, scores] = benchmarkOperation(@() predictPipeline(pipeline, images), bench);
        methods(end + 1) = struct('Name', pipeline.Method, 'Labels', labels, 'Scores', scores, ...
            'Timing', timing, 'Parameters', pipeline.Parameters); %#ok<AGROW>
    end
end
measured = struct('Name', {}, 'Metrics', {}, 'InferenceSecondsPerImage', {}, 'ClassifierParameters', {}, ...
    'CombinedParameters', {});
for k = 1:numel(methods)
    measured(k) = struct('Name', methods(k).Name, 'Metrics', optlda.metrics(y, methods(k).Labels, methods(k).Scores), ...
        'InferenceSecondsPerImage', methods(k).Timing.SecondsPerSample, ...
        'ClassifierParameters', classifierCount(methods(k).Parameters), ...
        'CombinedParameters', methods(k).Parameters.CombinedParameterCount);
end
paired = struct([]);
reference_lda_mlp = find(string({methods.Name}) == "lda-mlp");
if ~isempty(reference_lda_mlp)
    spec = optlda.protocol("full");
    paired = optlda.pairedComparison(y, methods(reference_lda_mlp).Labels, methods(1).Labels, ...
        methods(reference_lda_mlp).Scores, methods(1).Scores, subjects, spec);
end

stamp = string(datetime('now', 'TimeZone', 'UTC', 'Format', 'yyyyMMdd''T''HHmmss''Z'''));
outputDirectory = fullfile(folders.testing, options.EvaluationMode + "-" + label + "-" + stamp);
mkdir(outputDirectory);
summary = struct('SchemaVersion', 1, 'Label', label, 'EvaluationMode', options.EvaluationMode, ...
    'Eligibility', eligibility, 'TestedUTC', testedUTC, 'FrozenUTC', string(frozen.FrozenUTC), ...
    'FrozenModelSHA256', string(frozen.ModelSHA256), 'ReferenceManifestSHA256', reference.ManifestSHA256, ...
    'Dataset', rmfield(info, {'FileSHA256', 'Filenames'}), 'TrainingOverlap', overlap, ...
    'Methods', stripROC(measured), ...
    'PairedOriginalLDAMLPvsOptimized', paired, 'TestDataUsedForSelection', false);
finalInternal.writeJSON(fullfile(outputDirectory, "test-summary.json"), summary);
filenames = info.Filenames;
save(fullfile(outputDirectory, "test-results.mat"), 'summary', 'measured', 'methods', 'y', 'subjects', 'filenames');
plotTesting(outputDirectory, measured, label, options.EvaluationMode, options.ShowFigures);
end

function n = classifierCount(parameters)
if isfield(parameters, 'ClassifierParameters')
    n = parameters.ClassifierParameters;
else
    n = parameters.NumClassifierParameters;
end
end

function plotTesting(folder, measured, label, mode, show)
visible = matlab.lang.OnOffSwitchState(show);
n = numel(measured);
fig = figure('Visible', visible, 'Color', 'w', 'Position', [100 100 300 * n 340]);
layout = tiledlayout(fig, 1, n, 'TileSpacing', 'compact', 'Padding', 'compact');
for k = 1:n
    ax = nexttile(layout);
    C = measured(k).Metrics.ConfusionMatrix;
    imagesc(ax, C);
    colormap(ax, flipud(gray(256)) * 0.6 + 0.4);
    axis(ax, 'square');
    for i = 1:2
        for j = 1:2
            text(ax, j, i, sprintf('%d', C(i, j)), 'HorizontalAlignment', 'center', 'FontSize', 16, 'FontWeight', 'bold');
        end
    end
    xticks(ax, 1:2); yticks(ax, 1:2);
    xticklabels(ax, ["Male", "Female"]); yticklabels(ax, ["Male", "Female"]);
    xlabel(ax, "Predicted"); ylabel(ax, "Actual");
    title(ax, sprintf('%s\n%d/%d correct', measured(k).Name, trace(C), sum(C, 'all')), 'Interpreter', 'none');
end
title(layout, sprintf('%s testing (%s) — confusion matrices of frozen models', mode, label), 'Interpreter', 'none');
exportgraphics(fig, fullfile(folder, "confusion-matrices.png"), 'Resolution', 200);
savefig(fig, fullfile(folder, "confusion-matrices.fig"));
close(fig);
if ~measured(1).Metrics.ROCValid
    return
end
fig = figure('Visible', visible, 'Color', 'w', 'Position', [100 100 640 560]);
ax = axes(fig);
hold(ax, 'on');
legends = strings(1, n);
for k = 1:n
    roc = measured(k).Metrics.ROC;
    width = 1.2 + 1.3 * (k == 1);
    plot(ax, roc.FPR, roc.TPR, '-', 'LineWidth', width);
    legends(k) = sprintf('%s (AUC %.3f)', measured(k).Name, measured(k).Metrics.AUC);
end
plot(ax, [0 1], [0 1], 'k:');
axis(ax, 'square'); grid(ax, 'on');
xlabel(ax, "False positive rate"); ylabel(ax, "True positive rate (female recall)");
legend(ax, [legends, "Chance"], 'Location', 'southeast', 'Interpreter', 'none');
title(ax, sprintf('%s testing (%s) — ROC of frozen models', mode, label), 'Interpreter', 'none');
exportgraphics(fig, fullfile(folder, "roc-curves.png"), 'Resolution', 200);
savefig(fig, fullfile(folder, "roc-curves.fig"));
close(fig);
end

function rows = stripROC(measured)
rows = measured;
for k = 1:numel(rows)
    rows(k).Metrics = rmfield(rows(k).Metrics, 'ROC');
end
end
