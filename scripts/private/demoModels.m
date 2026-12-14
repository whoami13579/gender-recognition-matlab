function [info, pipelines] = demoModels(options)
parents = ["results/final-evaluation", fullfile(options.OutputDirectory, "final-evaluation")];
[bundle, directory] = demoSavedRun(options.FinalRun, parents, ...
    "run-*", "model-manifest.json", "final training", "FinalRun", ...
    @(path) loadCompatible(path, options.TrainingProfile));
assert(~isempty(bundle), 'genderRecognition:DemoMissingModels', ...
    ['No compatible verified final models. Set FinalRun to a completed bundle, ' ...
    'or prepare one with run_final_training before the presentation.']);
info = bundle.Info;
info.OutputDirectory = directory;
pipelines = bundle.Pipelines;
end

function bundle = loadCompatible(directory, profile)
[pipelines, manifest, frozen, training, ~, comparison] = finalInternal.readBundle(directory);
assert(finalInternal.recordedProfile(frozen) == profile, 'genderRecognition:DemoDataScope', ...
    'The final model bundle differs from the selected demonstration scope (%s).', directory);
rows = [training.Results.Parameters].';
summary = struct2table(rows);
summary = addvars(summary, [pipelines.Method].', 'Before', 1, 'NewVariableNames', 'Method');
summary.ClassifierFitMs = 1000 * arrayfun(@(r) r.Timing.ClassifierFit.MedianSeconds, training.Results(:));
summary.PipelineFitMs = 1000 * arrayfun(@(r) r.Timing.PipelineFit.MedianSeconds, training.Results(:));
summary.ModelBytes = [manifest.Models.Bytes].';
selection = "unrecorded";
if isfield(frozen.SelectionProvenance, 'Source')
    selection = string(frozen.SelectionProvenance.Source);
end
info = struct('Context', "Course final full-training models", 'Synthetic', frozen.Synthetic, ...
    'Revision', string(frozen.RepositoryRevision), 'FrozenUTC', string(frozen.FrozenUTC), ...
    'CompletedUTC', string(training.CompletedUTC), 'ConfigurationSHA256', string(frozen.ConfigurationSHA256), ...
    'ManifestSHA256', finalInternal.checksum(fullfile(directory, "model-manifest.json"), true), ...
    'NumTrainingSamples', frozen.TrainingSamples, 'Summary', summary, ...
    'TrainingIntegrityDefect', training.MaterialIntegrityDefect, ...
    'Benchmark', training.Benchmark, 'Selection', selection, ...
    'SelectionProvenance', frozen.SelectionProvenance, 'TrainingDecodedSHA256', frozen.TrainingDecodedSHA256, ...
    'Comparison', comparison, 'TrainingPath', string(training.TrainingPath), 'Configurations', frozen.Configurations);
info.TrainingProfile = profile;
if isfield(frozen,'TrainingStats')
    info.TrainingStats = frozen.TrainingStats;
end
if profile == "general"
    info.Context = "General real training | frozen models";
elseif profile == "synthetic"
    info.Context = "Synthetic fixture final models";
end
bundle = struct('Info', info, 'Pipelines', pipelines);
end
