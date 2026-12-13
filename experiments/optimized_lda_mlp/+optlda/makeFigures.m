function files = makeFigures(runDirectory, options)
%MAKEFIGURES Cross-validation figures (PNG at 200 dpi and MATLAB FIG).
%   All figures use the run's saved results; nothing is recomputed.
arguments
    runDirectory (1, 1) string
    options.ShowFigures (1, 1) logical = false
end
folders = optlda.runFolders(runDirectory);
load(fullfile(folders.reports, "results.mat"), 'results');
r = results;
visible = matlab.lang.OnOffSwitchState(options.ShowFigures);
colors = struct('original', [0.35 0.35 0.35], 'optimized', [0.00 0.45 0.74], ...
    'male', [0.20 0.45 0.80], 'female', [0.85 0.33 0.10], 'selected', [0.85 0.10 0.10]);
names = string({r.AblationSummary.Name});
original = r.Ablations(names == "original");
combined = r.Ablations(names == "combined");
files = strings(0, 1);
y = labelsFrom(original);

% 1. Staged search on all training images (training-only inner folds).
fig = newFigure(visible, [100 100 1500 820]);
layout = tiledlayout(fig, 2, 3, 'TileSpacing', 'compact', 'Padding', 'compact');
title(layout, "Final configuration search — inner 4-fold subject-grouped CV on training images only");
for s = 1:numel(r.FinalSelection.Stages)
    stage = r.FinalSelection.Stages(s);
    ax = nexttile(layout);
    if ~stage.Enabled
        axis(ax, 'off');
        continue
    end
    accuracy = 100 * [stage.Table.Correct] / r.FinalSelection.NumTrainingRows;
    plot(ax, 1:numel(accuracy), accuracy, 'o', 'Color', colors.optimized, 'MarkerFaceColor', colors.optimized);
    hold(ax, 'on');
    plot(ax, stage.SelectedIndex, accuracy(stage.SelectedIndex), 'p', 'MarkerSize', 16, ...
        'Color', colors.selected, 'MarkerFaceColor', colors.selected);
    plot(ax, 1, accuracy(1), 'ks', 'MarkerSize', 10);
    grid(ax, 'on');
    xlabel(ax, "Candidate (1 = incumbent)");
    ylabel(ax, "Inner out-of-fold accuracy (%)");
    title(ax, "Stage " + s + ": " + stage.Name);
    legend(ax, ["Candidates", "Selected", "Incumbent"], 'Location', 'best');
    if numel(accuracy) <= 14
        xticks(ax, 1:numel(accuracy));
        xticklabels(ax, shortLabels(stage));
        xtickangle(ax, 35);
    end
end
files(end + 1) = saveFigure(fig, folders.figures, "01-hyperparameter-search");

% 2. Accuracy versus decision threshold.
fig = newFigure(visible, [100 100 1300 520]);
layout = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
yTrain = y;
thresholdCurve(nexttile(layout), yTrain, r.FinalSelection.OOFLogits, r.FinalModelSummary.ThresholdProbability, ...
    "Training-only inner OOF scores (selection data)", colors);
thresholdCurve(nexttile(layout), y, combined.Logits, NaN, ...
    "Nested outer-fold scores, optimized (descriptive only)", colors);
title(layout, "Accuracy versus probability threshold (female = positive class)");
files(end + 1) = saveFigure(fig, folders.figures, "02-accuracy-vs-threshold");

% 3. Accuracy and AUC of each procedure (nested CV).
fig = newFigure(visible, [100 100 1300 520]);
layout = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
a = r.AblationSummary;
barWithError(nexttile(layout), 100 * [a.MeanAccuracy], 100 * [a.StdAccuracy], names, ...
    "Accuracy (%) — mean ± SD over 5 outer folds", colors.optimized, [80 100]);
barWithError(nexttile(layout), [a.MeanAUC], [a.StdAUC], names, ...
    "AUC — mean ± SD over 5 outer folds", colors.optimized, [0.9 1.0]);
title(layout, "Nested cross-validation of each optimization procedure (ablation)");
files(end + 1) = saveFigure(fig, folders.figures, "03-ablation-accuracy-auc");

% 4. Fisher LDA score distributions.
fig = newFigure(visible, [100 100 1300 520]);
layout = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
ldaPanel(nexttile(layout), original, y, "Original: in-sample training scores vs outer validation", colors);
ldaPanel(nexttile(layout), combined, y, "Optimized: scores the MLP trains on vs outer validation", colors);
title(layout, "Fisher LDA one-dimensional scores (outer fold 1: MLP training scores vs unseen validation images)");
files(end + 1) = saveFigure(fig, folders.figures, "04-lda-score-distributions");

% 5. Training loss curves (each loss on its own axis).
fig = newFigure(visible, [100 100 1300 520]);
layout = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
lossPanel(nexttile(layout), original, "Original (outer-fold models)", colors.original);
lossPanel(nexttile(layout), combined, "Optimized (outer-fold models)", colors.optimized);
title(layout, "MLP training loss per epoch (training data; validation loss only with early stopping)");
files(end + 1) = saveFigure(fig, folders.figures, "05-training-loss-curves");

% 6. Confusion matrices (pooled nested-CV predictions).
fig = newFigure(visible, [100 100 1000 450]);
layout = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
confusionPanel(nexttile(layout), original.Pooled.ConfusionMatrix, "Original LDA + MLP");
confusionPanel(nexttile(layout), combined.Pooled.ConfusionMatrix, "Optimized LDA + MLP");
title(layout, "Nested CV confusion matrices (all " + numel(y) + " training images, out-of-fold)");
files(end + 1) = saveFigure(fig, folders.figures, "06-confusion-matrices");

% 7. ROC curves (pooled nested-CV scores).
fig = newFigure(visible, [100 100 640 560]);
ax = axes(fig);
plot(ax, original.Pooled.ROC.FPR, original.Pooled.ROC.TPR, '-', 'LineWidth', 2, 'Color', colors.original);
hold(ax, 'on');
plot(ax, combined.Pooled.ROC.FPR, combined.Pooled.ROC.TPR, '-', 'LineWidth', 2, 'Color', colors.optimized);
plot(ax, [0 1], [0 1], 'k:');
axis(ax, 'square');
grid(ax, 'on');
xlabel(ax, "False positive rate (male predicted female)");
ylabel(ax, "True positive rate (female recall)");
legend(ax, [sprintf("Original (pooled AUC %.4f, fold mean %.4f)", original.Pooled.AUC, original.MeanAUC), ...
    sprintf("Optimized (pooled AUC %.4f, fold mean %.4f)", combined.Pooled.AUC, combined.MeanAUC), "Chance"], ...
    'Location', 'southeast');
title(ax, "Nested CV ROC (out-of-fold scores)");
files(end + 1) = saveFigure(fig, folders.figures, "07-roc-curves");

% 8. Preprocessing comparison (training-only inner CV, final search).
prepStage = r.FinalSelection.Stages(string({r.FinalSelection.Stages.Name}) == "preprocessing");
if prepStage.Enabled
    fig = newFigure(visible, [100 100 1300 520]);
    layout = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
    labels = shortLabels(prepStage);
    barWithError(nexttile(layout), 100 * [prepStage.Table.Correct] / r.FinalSelection.NumTrainingRows, ...
        100 * [prepStage.Table.StdAccuracy], labels, "Inner OOF accuracy (%) ± fold SD", colors.optimized, [70 100]);
    barWithError(nexttile(layout), [prepStage.Table.MeanAUC], zeros(1, numel(prepStage.Table)), labels, ...
        "Inner mean AUC", colors.optimized, [0.85 1.0]);
    title(layout, "Preprocessing variants (default LDA ridge and MLP; training images only)");
    files(end + 1) = saveFigure(fig, folders.figures, "08-preprocessing-comparison");
end

% 9. Computational cost.
fig = newFigure(visible, [100 100 1300 450]);
layout = tiledlayout(fig, 1, 3, 'TileSpacing', 'compact', 'Padding', 'compact');
c = r.Cost;
pairBars(nexttile(layout), [c.original.FitTiming.MedianSeconds, c.optimized.FitTiming.MedianSeconds], ...
    "Fit time from raw images (s)", colors);
pairBars(nexttile(layout), 1000 * [c.original.InferenceTiming.SecondsPerSample, c.optimized.InferenceTiming.SecondsPerSample], ...
    "Inference per image (ms)", colors);
pairBars(nexttile(layout), [c.original.Parameters.ClassifierParameters, c.optimized.Parameters.ClassifierParameters], ...
    "Trainable classifier parameters", colors);
title(layout, sprintf("Cost on %d training images (median of %d runs after %d warm-ups)", ...
    c.original.FitSamples, c.original.FitTiming.NumRepeats, c.original.FitTiming.WarmupRuns));
files(end + 1) = saveFigure(fig, folders.figures, "09-computational-cost");

% 10. Seed stability of the fixed configurations.
fig = newFigure(visible, [100 100 1100 450]);
layout = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
s = r.Stability;
ax = nexttile(layout);
plot(ax, 1:numel(s.Seeds), 100 * s.Accuracy(1, :), '-o', 'Color', colors.original, 'LineWidth', 1.5);
hold(ax, 'on');
plot(ax, 1:numel(s.Seeds), 100 * s.Accuracy(2, :), '-o', 'Color', colors.optimized, 'LineWidth', 1.5);
xticks(ax, 1:numel(s.Seeds)); xticklabels(ax, string(s.Seeds)); grid(ax, 'on');
xlabel(ax, "MLP random seed (predefined)"); ylabel(ax, "Fixed-config 5-fold accuracy (%)");
legend(ax, ["Original", "Optimized (selection-biased)"], 'Location', 'best');
ax = nexttile(layout);
plot(ax, 1:numel(s.Seeds), s.AUC(1, :), '-o', 'Color', colors.original, 'LineWidth', 1.5);
hold(ax, 'on');
plot(ax, 1:numel(s.Seeds), s.AUC(2, :), '-o', 'Color', colors.optimized, 'LineWidth', 1.5);
xticks(ax, 1:numel(s.Seeds)); xticklabels(ax, string(s.Seeds)); grid(ax, 'on');
xlabel(ax, "MLP random seed (predefined)"); ylabel(ax, "Fixed-config mean fold AUC");
title(layout, "Seed stability (configurations fixed; not used for selection)");
files(end + 1) = saveFigure(fig, folders.figures, "10-seed-stability");
end

function y = labelsFrom(result)
y = NaN(size(result.Logits));
for f = 1:numel(result.Folds)
    y(result.Folds(f).ValidationIndices) = result.Folds(f).ValidationLabels;
end
end

function fig = newFigure(visible, position)
fig = figure('Visible', visible, 'Color', 'w', 'Position', position);
end

function path = saveFigure(fig, folder, name)
path = fullfile(folder, name + ".png");
exportgraphics(fig, path, 'Resolution', 200);
savefig(fig, fullfile(folder, name + ".fig"));
close(fig);
end

function labels = shortLabels(stage)
labels = strings(1, numel(stage.Configurations));
for c = 1:numel(stage.Configurations)
    config = stage.Configurations{c};
    switch stage.Name
        case "preprocessing"
            p = config.Preprocessing;
            parts = sprintf('%d', p.ImageSize(1));
            if p.CropFraction < 1, parts = [parts sprintf(' crop%.1f', p.CropFraction)]; end %#ok<AGROW>
            if p.Photometric ~= "none", parts = [parts ' ' char(p.Photometric)]; end %#ok<AGROW>
            if p.Mask ~= "none", parts = [parts ' ' char(p.Mask)]; end %#ok<AGROW>
            labels(c) = parts;
        case "lda"
            prefix = "";
            if config.FeatureNormalization == "pixel-zscore", prefix = "z "; end
            labels(c) = prefix + sprintf('%g', config.LDA.Regularization);
        case "feature-fitting"
            labels(c) = config.FeatureFitting.Mode;
        case "threshold"
            labels(c) = config.Threshold.Rule;
        case "training"
            names = ["incumbent", "early stop", "cosine lr", "adam", "he init", "ensemble 5"];
            labels(c) = names(min(c, numel(names)));
        otherwise
            labels(c) = string(c);
    end
end
end

function thresholdCurve(ax, y, logits, selected, heading, colors)
grid01 = linspace(0.01, 0.99, 197);
p = 1 ./ (1 + exp(-logits));
accuracy = arrayfun(@(t) mean((p > t) == y), grid01);
balanced = arrayfun(@(t) (mean(p(y == 1) > t) + mean(p(y == 0) <= t)) / 2, grid01);
plot(ax, grid01, 100 * accuracy, '-', 'LineWidth', 2, 'Color', colors.optimized);
hold(ax, 'on');
plot(ax, grid01, 100 * balanced, '--', 'LineWidth', 1.5, 'Color', colors.female);
xline(ax, 0.5, 'k:', 'p = 0.5');
if isfinite(selected)
    xline(ax, selected, '-', sprintf('selected %.3f', selected), 'Color', colors.selected);
end
grid(ax, 'on');
xlabel(ax, "Probability threshold");
ylabel(ax, "Accuracy (%)");
ylim(ax, [40 100]);
legend(ax, ["Accuracy", "Balanced accuracy"], 'Location', 'south');
title(ax, heading);
end

function barWithError(ax, values, errors, labels, heading, color, limits)
bar(ax, values, 'FaceColor', color);
hold(ax, 'on');
if any(errors > 0)
    errorbar(ax, 1:numel(values), values, errors, 'k.', 'LineWidth', 1.2);
end
for k = 1:numel(values)
    text(ax, k, values(k), sprintf('%.4g', values(k)), 'HorizontalAlignment', 'center', ...
        'VerticalAlignment', 'bottom', 'FontSize', 8);
end
xticks(ax, 1:numel(values));
xticklabels(ax, labels);
xtickangle(ax, 30);
ylim(ax, limits);
grid(ax, 'on');
title(ax, heading);
end

function ldaPanel(ax, result, y, heading, colors)
train0 = [];
train1 = [];
held0 = [];
held1 = [];
for f = 1  % one fold: folds may select different scalings, so pooling would mix scales
    fold = result.Folds(f);
    yt = y(fold.TrainIndices);
    yv = y(fold.ValidationIndices);
    t = fold.TrainingScoresUsedByMLP;
    v = fold.ValidationLDAScores;
    train0 = [train0; t(yt == 0)]; %#ok<AGROW>
    train1 = [train1; t(yt == 1)]; %#ok<AGROW>
    held0 = [held0; v(yv == 0)]; %#ok<AGROW>
    held1 = [held1; v(yv == 1)]; %#ok<AGROW>
end
edges = linspace(min([train0; train1; held0; held1]), max([train0; train1; held0; held1]), 45);
histogram(ax, train0, edges, 'Normalization', 'pdf', 'FaceColor', colors.male, 'FaceAlpha', 0.25, 'EdgeColor', 'none');
hold(ax, 'on');
histogram(ax, train1, edges, 'Normalization', 'pdf', 'FaceColor', colors.female, 'FaceAlpha', 0.25, 'EdgeColor', 'none');
histogram(ax, held0, edges, 'Normalization', 'pdf', 'DisplayStyle', 'stairs', 'EdgeColor', colors.male, 'LineWidth', 1.8);
histogram(ax, held1, edges, 'Normalization', 'pdf', 'DisplayStyle', 'stairs', 'EdgeColor', colors.female, 'LineWidth', 1.8);
grid(ax, 'on');
xlabel(ax, "LDA score (unit Fisher direction)");
ylabel(ax, "Density");
legend(ax, ["Male, MLP training scores", "Female, MLP training scores", ...
    "Male, outer validation", "Female, outer validation"], 'Location', 'best');
title(ax, heading);
end

function lossPanel(ax, result, heading, color)
hold(ax, 'on');
lossName = result.Folds(1).Loss;
for f = 1:numel(result.Folds)
    fold = result.Folds(f);
    plot(ax, 0:numel(fold.TrainingLossHistory) - 1, fold.TrainingLossHistory, '-', 'Color', color, 'LineWidth', 1.2);
    if ~isempty(fold.ValidationLossHistory) && any(isfinite(fold.ValidationLossHistory))
        plot(ax, 0:numel(fold.ValidationLossHistory) - 1, fold.ValidationLossHistory, '--', 'Color', color, 'LineWidth', 1);
    end
end
grid(ax, 'on');
xlabel(ax, "Epoch");
if lossName == "bce"
    ylabel(ax, "Binary cross-entropy (nats per image)");
else
    ylabel(ax, "Mean squared error of probability");
end
title(ax, heading + " — " + upper(lossName) + " loss");
end

function confusionPanel(ax, C, heading)
imagesc(ax, C);
colormap(ax, flipud(gray(256)) * 0.6 + 0.4);
axis(ax, 'square');
for i = 1:2
    for j = 1:2
        text(ax, j, i, sprintf('%d', C(i, j)), 'HorizontalAlignment', 'center', 'FontSize', 18, 'FontWeight', 'bold');
    end
end
xticks(ax, 1:2); yticks(ax, 1:2);
xticklabels(ax, ["Male", "Female"]); yticklabels(ax, ["Male", "Female"]);
xlabel(ax, "Predicted class"); ylabel(ax, "Actual class");
title(ax, sprintf('%s — %d/%d correct', heading, trace(C), sum(C, 'all')));
end

function pairBars(ax, values, heading, colors)
b = bar(ax, values, 'FaceColor', 'flat');
b.CData = [colors.original; colors.optimized];
xticks(ax, 1:2);
xticklabels(ax, ["Original", "Optimized"]);
for k = 1:2
    text(ax, k, values(k), sprintf('%.4g', values(k)), 'HorizontalAlignment', 'center', 'VerticalAlignment', 'bottom');
end
grid(ax, 'on');
title(ax, heading);
end
