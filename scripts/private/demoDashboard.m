function demoDashboard(demo, pipelines, options, environment, initial)
% Keep one presentation window and one verified snapshot per invocation.
tag = 'gender-recognition-dashboard';
existing = findall(groot, 'Type', 'figure', 'Tag', tag);
fig = uifigure('Name', 'Gender Recognition | Experiment Results', 'Tag', tag, ...
    'Color', 'white', 'Position', [70 70 1180 675], 'Visible', 'off');
try
    frame = uigridlayout(fig, [1 1], 'Padding', [8 8 8 8], 'BackgroundColor', [1 1 1]);
    tabs = uitabgroup(frame);
    labels = ["Overview", "Feature Extraction", "Baseline Cross-Validation", ...
        "Nested Cross-Validation", "Final Models", "Single Image Prediction", "Independent Testing"];
    if demo.Independent.Status == "complete" && ~demo.Independent.OfficialEvaluation
        labels(7) = demo.Independent.Context;
    end
    for k = 1:numel(labels)
        tab(k) = uitab(tabs, 'Title', labels(k)); %#ok<AGROW>
    end
    rendered = false(size(labels));
    tabs.SelectionChangedFcn = @(~, event) populate(event.NewValue);
    populate(tab(1));
    delete(existing);
    fig.Visible = 'on';
catch cause
    delete(fig);
    rethrow(cause);
end

    function populate(selected)
        k = find(tab == selected, 1);
        if isempty(k) || rendered(k)
            return
        end
        try
            switch k
                case 1
                    pages = overview(demo, environment);
                case 2
                    pages = demoFeaturePages(demo.Final, pipelines, options);
                case 3
                    pages = demoPresentation.evaluationPages(demo.Baseline, "Baseline");
                case 4
                    pages = [demoPresentation.evaluationPages(demo.Nested, "Nested"), ...
                        demoPresentation.comparisonPages(demo.Baseline, demo.Nested), ...
                        demoSearchPages(demo.Nested, options.Verbosity)];
                case 5
                    pages = demoPresentation.modelPages(demo.Final, pipelines, demo.Independent);
                case 6
                    picker = @() chooseDashboardImage(pipelines, options);
                    if ~isempty(initial{1})
                        predictionPanel(selected, picker, initial{:});
                    else
                        predictionPanel(selected, picker);
                    end
                    rendered(k) = true;
                    return
                case 7
                    pages = demoPresentation.evaluationPages(demo.Independent, "independent");
            end
            demoPresentation.showPages(selected, pages, options.OutputDirectory);
            rendered(k) = true;
        catch cause
            if k == 1
                rethrow(cause);
            end
            delete(selected.Children);
            failure = uigridlayout(selected, [1 1]);
            uilabel(failure, 'Text', "Could not display this tab. " + cause.message, ...
                'WordWrap', 'on', 'FontSize', 14, 'Tag', 'demo-render-error');
            fprintf(2, 'Dashboard %s: %s\n', labels(k), cause.message);
            if options.Verbosity == "debug"
                fprintf(2, '%s\n', getReport(cause, 'extended', 'hyperlinks', 'off'));
            end
        end
    end
end

function [prediction, pixels, processed] = chooseDashboardImage(pipelines, options)
path = options.ImagePicker(options.MenuInput, true);
prediction = [];
pixels = [];
processed = [];
if strlength(string(path)) > 0
    options.ImagePath = string(path);
    options.ShowFigures = false;
    [prediction, pixels, processed] = demoImage(pipelines, options);
end
end

function page = overview(demo, environment)
s = demoPresentation.style();
dataset = demo.Baseline.Metadata.Dataset;
partition = demo.Baseline.Partition;
baseline = demo.Baseline.Summary;
nested = demo.Nested.Summary;
data = table(s.Names.', 100*baseline.MeanAccuracy, baseline.MeanAUC, ...
    100*nested.MeanAccuracy, nested.MeanAUC, 'VariableNames', ...
    {'Method','Baseline accuracy (%)','Baseline AUC','Nested accuracy (%)','Nested AUC'});
[~, scope] = demoPresentation.cvProvenance(demo.Baseline);
testing = extractBefore(environment.Testing + " (", " (");
testingNote = "Testing directory: " + testing + " | Independent evaluation: " + demo.Independent.Status;
if isfield(environment, 'TestingNote')
    testingNote = environment.TestingNote;
end
notes = [scope; ...
    "Training size: " + dataset.NumImages + " images | " + sum(dataset.SubjectCounts) + " subjects | " + ...
    numel(s.Methods) + " methods"; ...
    "Cross-validation: " + partition.NumFolds + " stratified, subject-grouped outer folds | seed " + partition.RandomSeed; ...
    "Training directory: " + environment.Training + " | Baseline and nested CV: complete | Final models: 4 verified"; ...
    testingNote];
comparison = demoPresentation.comparisonPages(demo.Baseline, demo.Nested);
page = demoPresentation.page("Verified experiment summary", [1 2], comparison(1).Draw, notes, data);
page.ExportTitle = "Baseline vs nested outer CV - Verified experiment summary";
end
