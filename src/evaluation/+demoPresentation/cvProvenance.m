function [stage, source] = cvProvenance(run, context)
%CVPROVENANCE Use saved dataset and partition metadata, without identifiers.
arguments
    run struct
    context (1,1) string = ""
end
stage = "Baseline CV";
if string(run.Config.Mode) == "nested"
    stage = "Nested outer CV";
end
dataset = struct();
if isfield(run, 'Metadata') && isfield(run.Metadata, 'Dataset')
    dataset = run.Metadata.Dataset;
end
scope = "Training dataset (profile unavailable)";
if isfield(dataset, 'MatchesExpectedProfile')
    if dataset.MatchesExpectedProfile
        scope = "Course-profile training dataset";
    else
        scope = "Non-course-profile training dataset";
        % The demo declares synthetic scope only after validating the artifact.
        if startsWith(context, "Synthetic fixture") || ...
                (isfield(run, 'Context') && startsWith(run.Context, "Synthetic fixture"))
            scope = "Synthetic fixture training dataset";
        end
    end
end
if isfield(dataset,'TrainingProfile')
    scope = demoPresentation.trainingSummary(dataset);
elseif isfield(dataset, 'NumImages')
    scope = scope + " (" + dataset.NumImages + " images)";
end
source = scope + " | " + numel(run.Folds) + " outer validation folds";
if string(run.Status) ~= "complete"
    source = source + " | incomplete results";
end
end
