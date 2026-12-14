function options = trainingOptions(options)
profile = lower(string(options.TrainingProfile));
if profile == ""
    profile = "official";
    if isfield(options, 'Synthetic') && options.Synthetic
        profile = "synthetic";
    end
end
assert(any(profile == ["official","general","synthetic"]) && ...
    (~isfield(options,'Synthetic') || options.Synthetic == (profile == "synthetic")), ...
    'genderRecognition:DemoDataScope', 'Choose official, general or synthetic. Synthetic must agree with TrainingProfile.');
options.TrainingProfile = profile;
options.Synthetic = profile == "synthetic";
end
