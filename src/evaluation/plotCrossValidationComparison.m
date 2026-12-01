function plotCrossValidationComparison(baseline, nested, directory, context)
%PLOTCROSSVALIDATIONCOMPARISON Export the same grouped view used in the demo.
arguments
    baseline struct
    nested struct
    directory
    context (1,1) string = ""
end
pages = demoPresentation.comparisonPages(baseline, nested);
[ok, message] = mkdir(directory);
assert(ok, 'genderRecognition:CVExportFailed', '%s', message);
fig = figure('Visible', 'off', 'Color', 'white', 'Position', [100 100 1100 560]);
cleanup = onCleanup(@() close(fig));
layout = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact');
pages(1).Draw([nexttile(layout), nexttile(layout)]);
title(layout, 'Baseline and nested outer results');
subtitle(layout, strjoin([context, pages(1).Note], " | "));
saveCVFigure(fig, directory, "baseline-vs-nested");
end
