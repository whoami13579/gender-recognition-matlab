function [identity, detail] = demoCatalogTraining(options)
[~, index, report] = finalInternal.loadImages(options.TrainingPath);
report = finalInternal.validateTraining(report,index,crossValidationConfig(struct('TrainingProfile',options.TrainingProfile)));
identity = struct('Name', "configured training dataset", 'Path', options.TrainingPath, ...
    'Digest', report.DecodedSHA256, 'SampleCount', report.NumImages, 'TrainingProfile', options.TrainingProfile, 'Synthetic', options.Synthetic);
detail = "Available (" + report.NumImages + " images) | " + options.TrainingProfile;
end
