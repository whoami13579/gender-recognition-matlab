function fig = showTestingDashboard(directory, outputDirectory)
%SHOWTESTINGDASHBOARD Browse one saved evaluation, even with its dataset offline.
arguments
    directory (1,1) string
    outputDirectory (1,1) string = "results/demo"
end
[records, metadata, dataset] = loadIndependentTestRun(directory);
[~, context] = finalInternal.testScope(string(metadata.EvaluationMode), metadata.Synthetic);
pages = demoPresentation.testingPages(records, context, metadata, dataset.Integrity);
outputDirectory = finalInternal.resolvePath(outputDirectory);
tag = 'gender-recognition-testing-dashboard';
existing = findall(groot, 'Type', 'figure', 'Tag', tag);
fig = uifigure('Name', 'Gender Recognition | Testing Dashboard', 'Tag', tag, ...
    'Color', 'white', 'Position', [70 70 1210 720], 'Visible', 'off');
try
    frame = uigridlayout(fig, [2 2], 'RowHeight', {32, '1x'}, ...
        'ColumnWidth', {'1x', 170}, 'BackgroundColor', [1 1 1]);
    uilabel(frame, 'Text', context + " | " + string(metadata.CompletedUTC), 'FontSize', 14, 'FontWeight', 'bold');
    uibutton(frame, 'Text', 'Export testing results', 'ButtonPushedFcn', @(~, ~) exportResults());
    tabs = uitabgroup(frame, 'Tag', 'testing-dashboard-tabs');
    tabs.Layout.Row = 2;
    tabs.Layout.Column = [1 2];
    for page = pages
        parent = uitab(tabs, 'Title', page.Name);
        demoPresentation.showPages(parent, page, outputDirectory, false);
    end
    demoPresentation.testingPredictions(uitab(tabs, 'Title', 'Individual Predictions'), metadata, dataset);
    drawnow;
    delete(existing);
    fig.Visible = 'on';
catch cause
    delete(fig);
    rethrow(cause);
end
fprintf('Figure available: Gender Recognition | Testing Dashboard\n');

    function exportResults()
        try
            lock = finalInternal.artifactWriteLock(); %#ok<NASGU>
            [target, staging] = finalInternal.newRun(outputDirectory, "figures-");
            exportTestingRun(directory, fullfile(staging, "independent"));
            finalInternal.moveArtifact(staging, target);
            fprintf('Local testing exports: %s\n', target);
            uialert(fig, target, 'Testing results exported', 'Icon', 'success');
        catch cause
            uialert(fig, cause.message, 'Export failed');
        end
    end
end
