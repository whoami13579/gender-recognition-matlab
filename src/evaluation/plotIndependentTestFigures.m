function plotIndependentTestFigures(records, comparison, directory, synthetic, metadata)
%PLOTINDEPENDENTTESTFIGURES Plot saved testing records and optional CV summaries.
style = demoPresentation.style([records.Method]);
names = style.ShortNames;
stage = records(1).EvaluationStage;
mode = "official";
if stage == "retrospective-validation"
    mode = "retrospective";
elseif stage == "general-evaluation"
    mode = "general";
end
[~, tag] = finalInternal.testScope(mode, synthetic);
[ok, message] = mkdir(directory);
assert(ok, 'genderRecognition:FinalExportFailed', '%s', message);
if nargin < 5
    metadata = struct('Synthetic',synthetic);
end
pages = demoPresentation.testingPages(records,tag,metadata);
pageNames = ["accuracy-auc", "test-roc", "confusion-matrices", "inference-time"];
for k = 1:numel(pageNames)
    demoPresentation.exportPage(pages(k+1), directory, pageNames(k));
end

fig = newFigure([1260 485]);
cleanup = onCleanup(@() close(fig));
layout = tiledlayout(fig, 1, 3, 'TileSpacing', 'compact');
timings = [records.Timing];
training = [timings.Training];
inference = [timings.Inference];
plotCosts(nexttile(layout), names, timingMedians(training), "Fit (ms)", ["Classifier", "Full pipeline"]);
plotCosts(nexttile(layout), names, timingMedians(inference), "Inference (ms)", ["Classifier", "Full pipeline"]);
plotCosts(nexttile(layout), names, [[records.NumClassifierParameters].' [records.CombinedParameterCount].'], ...
    "Fitted parameters", ["Classifier", "Combined"]);
batch = records(1).NumEvaluationSamples + " evaluation images per inference batch";
fitCount = unique([records.NumTrainingSamples]);
trainingSizes = strjoin(string(fitCount), ", ");
demoPresentation.chartHeading(layout, tag + " - Computational cost", ...
    [batch + " | frozen final models"; "Full-training fit sizes: " + trainingSizes + " images."; ...
    "In-memory median fit and inference times in milliseconds."]);
saveCVFigure(fig, directory, "computational-cost");
clear cleanup

if mode == "general" || numel(comparison.Baseline.MeanAccuracy) ~= numel(records) || ...
        numel(comparison.Nested.MeanAccuracy) ~= numel(records)
    return
end
fig = newFigure([1100 520]);
cleanup = onCleanup(@() close(fig));
layout = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact');
colors = [0.15 0.40 0.62; 0.74 0.36 0.16; 0.13 0.52 0.45];
for metric = ["Accuracy", "AUC"]
    ax = nexttile(layout);
    values = [comparison.Baseline.("Mean" + metric)(:), comparison.Nested.("Mean" + metric)(:), ...
        [records.(metric)].'];
    plotMetric(ax, names, values, metric, colors);
end
legend(ax, ["Fixed baseline CV mean", "Nested outer CV mean", tag], 'Location', 'southoutside');
scope = "Course-profile training dataset";
if synthetic
    scope = "Synthetic fixture training dataset";
elseif mode == "retrospective"
    scope = "Training dataset";
end
if isfield(metadata,'TrainingStats')
    scope = demoPresentation.trainingSummary(metadata.TrainingStats);
end
demoPresentation.chartHeading(layout, "Outer CV vs " + lower(tag), ...
    [scope + " | baseline and nested outer-fold means"; ...
    tag + " | " + batch + " | frozen final models"; "Accuracy and AUC are displayed as fractions."]);
saveCVFigure(fig, directory, "cross-validation-vs-independent");
end

function fig = newFigure(dimensions)
fig = figure('Visible', 'off', 'Color', 'white', 'Position', [100 100 dimensions]);
end

function values = timingMedians(scope)
classifier = [scope.Classifier];
pipeline = [scope.Pipeline];
values = 1e3 * [[classifier.MedianSeconds].' [pipeline.MedianSeconds].'];
end

function plotMetric(ax, names, values, metric, colors)
drawBars(ax, names, values, colors);
ylim(ax, [0 1.05]);
yticks(ax, 0:0.2:1);
ylabel(ax, metric);
if iscolumn(values)
    text(ax, 1:numel(names), values + 0.017, compose("%.3f", values), ...
        'HorizontalAlignment', 'center');
end
end

function plotCosts(ax, names, values, metric, scopes)
drawBars(ax, names, values, [0.15 0.40 0.62; 0.13 0.52 0.45]);
if all(values(:) > 0)
    ax.YScale = 'log';
end
ylabel(ax, metric);
legend(ax, scopes, 'Location', 'southoutside');
end

function drawBars(ax, names, values, colors)
if isscalar(names) && size(values, 2) > 1
    values(2, :) = NaN;
    xlim(ax, [0.45 1.55]);
end
bars = bar(ax, values, 'EdgeColor', 'none');
for k = 1:numel(bars)
    bars(k).FaceColor = colors(k, :);
end
set(ax, 'XTick', 1:numel(names), 'XTickLabel', names, 'XTickLabelRotation', 18, 'FontSize', 11);
grid(ax, 'on');
end
