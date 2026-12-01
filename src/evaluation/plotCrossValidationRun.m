function plotCrossValidationRun(results, directory, foldROC, context)
%PLOTCROSSVALIDATIONRUN Export comparisons from in-memory or reloaded records.
arguments
    results struct
    directory
    foldROC (1,1) logical = false
    context (1,1) string = ""
end
makeDirectory(directory);
[stage, source] = demoPresentation.cvProvenance(results, context);
names = replace(upper(replace(results.Methods, "-", " + ")), "BAYES", "Bayes");
standard = demoPresentation.style();
if string(results.Status) == "complete" && isequal(results.Methods, standard.Methods)
    displayRun = results;
    % Direct experiment exports can be requested before the run directory is committed.
    displayRun.OutputDirectory = string(directory);
    if strlength(context) > 0
        displayRun.Context = context;
    end
    pages = demoPresentation.evaluationPages(displayRun, stage);
    demoPresentation.exportPages(pages, directory);
    if foldROC && ~isempty(results.Records)
        demoPresentation.exportPage(demoPresentation.foldROCPage(displayRun), directory, "fold-roc");
    end
    return
end
fig = figure('Visible', 'off', 'Color', 'white', 'Position', [100 100 720 580]);
cleanup = onCleanup(@() close(fig));
layout = tiledlayout(fig, 1, 1, 'TileSpacing', 'compact');
plotCrossValidationMeanROC(results, nexttile(layout), stage);
demoPresentation.chartHeading(layout, stage + " - Mean ROC", source);
saveCVFigure(fig, directory, 'mean-roc');
clear cleanup

if foldROC && ~isempty(results.Records)
    fig = figure('Visible', 'off', 'Color', 'white', 'Position', [100 100 1000 820]);
    cleanup = onCleanup(@() close(fig));
    layout = tiledlayout(fig, 2, 2, 'TileSpacing', 'compact');
    for k = 1:numel(names)
        ax = nexttile(layout);
        rows = results.Records([results.Records.Method] == results.Methods(k));
        if ~isempty(rows)
            [~, order] = sort([rows.FoldNumber]);
            plotROCCurves(rows(order), ax);
            grid(ax, 'on');
        end
        title(ax, names(k));
    end
    demoPresentation.chartHeading(layout, stage + " - Fold ROC", ...
        [source; "One ROC per held-out outer fold."]);
    saveCVFigure(fig, directory, 'fold-roc');
    clear cleanup
end

fig = figure('Visible', 'off', 'Color', 'white', 'Position', [100 100 1000 410]);
cleanup = onCleanup(@() close(fig));
layout = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact');
summary = results.Summary;
metricPanel(nexttile(layout), names, summary.MeanAccuracy, summary.StdAccuracy, 'Accuracy');
metricPanel(nexttile(layout), names, summary.MeanAUC, summary.StdAUC, 'AUC');
demoPresentation.chartHeading(layout, stage + " - Accuracy and AUC", ...
    [source; "Accuracy and AUC are fractions. Bars show fold mean and sample SD."]);
saveCVFigure(fig, directory, 'accuracy-auc');
clear cleanup

fig = figure('Visible', 'off', 'Color', 'white', 'Position', [100 100 1280 720]);
cleanup = onCleanup(@() close(fig));
layout = tiledlayout(fig, 2, 3, 'TileSpacing', 'compact');
timings = ["PipelineFit", "ClassifierFit", "PipelineInference", "ClassifierInference"];
headings = ["Pipeline fit", "Classifier fit", "Pipeline batch inference", "Classifier batch inference"];
tiles = [1 2 4 5];
for k = 1:numel(timings)
    ax = nexttile(layout, tiles(k));
    metricPanel(ax, names, summary.("MeanMedian" + timings(k) + "Seconds"), ...
        summary.("StdMedian" + timings(k) + "Seconds"), 'Seconds');
    title(ax, headings(k));
end
countPanel(nexttile(layout, 3), names, summary.FoldClassifierParameters, 'Classifier parameters');
countPanel(nexttile(layout, 6), names, summary.FoldCombinedParameters, 'Combined parameters');
costNote = [source; "Timings show the mean and sample SD of fold medians in seconds."; ...
    "Parameter markers show the fold median and range."];
if ~isempty(results.Records)
    batch = strjoin(string(unique([results.Records.NumEvaluationSamples])), ', ');
    costNote(end+1) = "In-memory inference batch sizes: " + batch + " images.";
end
demoPresentation.chartHeading(layout, stage + " - Computational cost", costNote);
saveCVFigure(fig, directory, 'computational-cost');
end

function metricPanel(ax, names, values, deviations, label)
positions = 1:numel(names);
hold(ax, 'on');
bar(ax, positions, values, 'FaceColor', [0.15 0.40 0.62], 'EdgeColor', 'none');
% Latency error ranges start at zero when a large SD crosses the origin.
errorbar(ax, positions, values, min(deviations, values), deviations, ...
    'k.', 'LineWidth', 1.1, 'CapSize', 8);
formatPanel(ax, names, label);
if any(string(label) == ["Accuracy", "AUC"])
    ylim(ax, [0 max([1; values + deviations], [], 'omitmissing')]);
end
end

function countPanel(ax, names, counts, heading)
hold(ax, 'on');
for k = 1:numel(names)
    values = counts(k, isfinite(counts(k, :)));
    if ~isempty(values)
        plot(ax, [k k], [min(values) max(values)], '-', 'Color', [0.15 0.40 0.62], 'LineWidth', 2);
        plot(ax, k, median(values), 'o', 'MarkerFaceColor', [0.15 0.40 0.62], ...
            'MarkerEdgeColor', 'none', 'MarkerSize', 7);
    end
end
set(ax, 'YScale', 'log');
present = counts(isfinite(counts));
if ~isempty(present)
    ylim(ax, [min(present) / 1.4, max(present) * 1.4]);
end
formatPanel(ax, names, 'Count (log scale)');
title(ax, heading);
end

function formatPanel(ax, names, yLabel)
set(ax, 'XTick', 1:numel(names), 'XTickLabel', names, 'XTickLabelRotation', 20, 'FontSize', 10);
xlim(ax, [0.5 numel(names) + 0.5]);
ylabel(ax, yLabel);
grid(ax, 'on');
end

function makeDirectory(directory)
[ok, message] = mkdir(directory);
if ~ok
    error('genderRecognition:CVExportFailed', '%s', message);
end
end
