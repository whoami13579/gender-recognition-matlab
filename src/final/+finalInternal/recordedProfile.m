function profile = recordedProfile(data)
% Legacy bundles carry an explicit fixture flag. Legacy CV needs positive evidence.
if isfield(data,'TrainingProfile')
    profile = string(data.TrainingProfile);
    assert(isfield(data,'Synthetic') && isscalar(profile) && any(profile == ["official","general","synthetic"]) && ...
        data.Synthetic == (profile == "synthetic"), 'genderRecognition:DemoDataScope','Inconsistent training provenance.');
elseif isfield(data,'Synthetic')
    profile = "official";
    if data.Synthetic
        profile = "synthetic";
    end
elseif isfield(data,'MatchesExpectedProfile') && data.MatchesExpectedProfile
    profile = "official";
else
    error('genderRecognition:DemoProvenanceUnavailable','Legacy training scope unavailable. Run matching CV with an explicit profile.');
end
end
