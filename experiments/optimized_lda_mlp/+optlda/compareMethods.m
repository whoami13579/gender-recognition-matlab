function table = compareMethods(runDirectory, referenceRoot, options)
%COMPAREMETHODS Five-method comparison: project CV runs plus this run.
%   REFERENCEROOT contains cross-validation/baseline/run-* and
%   cross-validation/nested/run-* written by the project's
%   run_cross_validation on the same training images and outer folds.
%   Test rows come from this run's testing/*/test-summary.json files.
arguments
    runDirectory (1, 1) string
    referenceRoot (1, 1) string
    options.ShowFigures (1, 1) logical = false
end
folders = optlda.runFolders(runDirectory);
load(fullfile(folders.reports, "results.mat"), 'results');
baseline = readSummary(referenceRoot, "baseline");
nested = readSummary(referenceRoot, "nested");
methods = ["pca-bayes", "lda-bayes", "pca-mlp", "lda-mlp", "optimized-lda-mlp"];
labels = ["PCA + Bayes", "LDA + Bayes", "PCA + MLP", "Original LDA + MLP", "Optimized LDA + MLP"];
tests = dir(fullfile(folders.testing, "*", "test-summary.json"));
testSummaries = arrayfun(@(t) jsondecode(fileread(fullfile(t.folder, t.name))), tests, 'UniformOutput', false);

rows = {};
for k = 1:numel(methods)
    if k <= 4
        b = baseline(baseline.Method == methods(k), :);
        n = nested(nested.Method == methods(k), :);
        cvRows = {"Baseline CV (fixed defaults)", b; "Nested CV", n};
        for c = 1:2
            t = cvRows{c, 2};
            rows(end + 1, :) = cvRow(labels(k), cvRows{c, 1}, t.MeanAccuracy, t.StdAccuracy, ...
                t.TotalCorrect, t.TotalEvaluated, t.MeanAUC, [t.TN t.FP; t.FN t.TP], ...
                t.MeanMedianPipelineFitSeconds, t.MeanMedianPipelineInferencePerImageSeconds, ...
                string(t.ClassifierParametersRange), string(t.CombinedParametersRange)); %#ok<AGROW>
        end
    else
        fixed = results.Stability.FixedOptimized;
        a = results.AblationSummary(string({results.AblationSummary.Name}) == "combined");
        combined = results.Ablations(string({results.AblationSummary.Name}) == "combined");
        params = [combined.Folds.Parameters];
        rows(end + 1, :) = cvRow(labels(k), "Fixed-config CV (selection-biased reference)", ...
            fixed.MeanAccuracy, fixed.StdAccuracy, fixed.Pooled.NumCorrect, fixed.Pooled.NumSamples, ...
            fixed.MeanAUC, fixed.Pooled.ConfusionMatrix, NaN, NaN, ...
            string(results.FinalModelSummary.Parameters.ClassifierParameters), ...
            string(results.FinalModelSummary.Parameters.CombinedParameterCount)); %#ok<AGROW>
        rows(end + 1, :) = cvRow(labels(k), "Nested CV", a.MeanAccuracy, a.StdAccuracy, ...
            a.PooledCorrect, results.Training.NumImages, a.MeanAUC, a.ConfusionMatrix, ...
            NaN, NaN, rangeText([params.ClassifierParameters]), rangeText([params.CombinedParameterCount])); %#ok<AGROW>
    end
    for t = 1:numel(testSummaries)
        s = testSummaries{t};
        m = s.Methods(string({s.Methods.Name}) == methods(k));
        if isempty(m)
            continue
        end
        M = m.Metrics;
        if isempty(M.AUC)
            M.AUC = NaN; % jsondecode maps an undefined (single-class) AUC to []
        end
        rows(end + 1, :) = cvRow(labels(k), sprintf('%s testing (%s, n=%d)', s.EvaluationMode, s.Label, M.NumSamples), ...
            M.Accuracy, NaN, M.NumCorrect, M.NumSamples, M.AUC, M.ConfusionMatrix, NaN, ...
            m.InferenceSecondsPerImage, string(m.ClassifierParameters), string(m.CombinedParameters)); %#ok<AGROW>
    end
end
table = cell2table(rows, 'VariableNames', {'Method', 'Evaluation', 'Accuracy', 'AccuracySD', ...
    'Correct', 'Total', 'BalancedAccuracy', 'AUC', 'Precision', 'Recall', 'Specificity', 'F1', ...
    'TN', 'FP', 'FN', 'TP', 'FitSeconds', 'InferenceSecondsPerImage', 'ClassifierParameters', 'CombinedParameters'});
writetable(table, fullfile(folders.reports, "five-method-comparison.csv"));
plotComparison(table, folders.figures, labels, options.ShowFigures);
end

function row = cvRow(method, evaluation, accuracy, sd, correct, total, auc, C, fitSeconds, inferSeconds, classifier, combined)
tn = C(1, 1); fp = C(1, 2); fn = C(2, 1); tp = C(2, 2);
precision = tp / (tp + fp);
recall = tp / (tp + fn);
specificity = tn / (tn + fp);
f1 = 2 * tp / (2 * tp + fp + fn);
row = {method, string(evaluation), accuracy, sd, correct, total, (recall + specificity) / 2, auc, ...
    precision, recall, specificity, f1, tn, fp, fn, tp, fitSeconds, inferSeconds, classifier, combined};
end

function text = rangeText(values)
if min(values) == max(values)
    text = string(values(1));
else
    text = sprintf('%d-%d', min(values), max(values));
end
text = string(text);
end

function t = readSummary(root, mode)
runs = dir(fullfile(root, "cross-validation", mode, "run-*"));
assert(~isempty(runs), 'optlda:MissingReference', 'No %s reference run found.', mode);
[~, newest] = max([runs.datenum]);
t = readtable(fullfile(runs(newest).folder, runs(newest).name, "method-summary.csv"), 'TextType', 'string');
end

function plotComparison(table, folder, labels, show)
fig = figure('Visible', matlab.lang.OnOffSwitchState(show), 'Color', 'w', 'Position', [100 100 1500 560]);
layout = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
evaluations = unique(table.Evaluation, 'stable');
evaluations = evaluations(~startsWith(evaluations, "Fixed-config"));
for metric = ["Accuracy", "AUC"]
    ax = nexttile(layout);
    values = NaN(numel(labels), numel(evaluations));
    for i = 1:numel(labels)
        for j = 1:numel(evaluations)
            hit = table.Method == labels(i) & table.Evaluation == evaluations(j);
            if any(hit)
                values(i, j) = table.(metric)(find(hit, 1));
            end
        end
    end
    if metric == "Accuracy"
        values = 100 * values;
    end
    bar(ax, values);
    xticks(ax, 1:numel(labels)); xticklabels(ax, labels); xtickangle(ax, 20);
    grid(ax, 'on');
    if metric == "Accuracy"
        ylabel(ax, "Accuracy (%)"); ylim(ax, [0 100]);
    else
        ylabel(ax, "AUC"); ylim(ax, [0 1]);
    end
    legend(ax, evaluations, 'Location', 'southoutside', 'NumColumns', 2, 'Interpreter', 'none');
    title(ax, metric + " by evaluation mode (separate scopes; not directly comparable across modes)");
end
title(layout, "Five-method comparison");
exportgraphics(fig, fullfile(folder, "11-five-method-comparison.png"), 'Resolution', 200);
savefig(fig, fullfile(folder, "11-five-method-comparison.fig"));
close(fig);
end
