function [trainingPath, testingPath] = resolveTrainingPath(trainingPath, testingPath)
% Validate the configured dataset roles before either directory is loaded.
arguments
    trainingPath (1,1) string
    testingPath (1,1) string = ""
end
rejectReservedPath(trainingPath);
trainingPath = finalInternal.resolvePath(trainingPath);
rejectReservedPath(trainingPath);

if ismissing(testingPath) || testingPath == ""
    testingPath = "";
    return
end
testingPath = finalInternal.resolvePath(testingPath);
assert(trainingPath ~= testingPath && ~(ispc && strcmpi(trainingPath, testingPath)), ...
    'genderRecognition:DemoDatasetOverlap', ...
    ['TrainingPath and TestingPath resolve to the same directory (%s). ' ...
    'Set TrainingPath and TestingPath to separate directories.'], trainingPath);
end

function rejectReservedPath(path)
assert(~any(strcmpi(split(replace(path, "\", "/"), "/"), "test")), ...
    'genderRecognition:IndependentTestPath', ...
    'TrainingPath (%s) contains a reserved test directory. Choose a separate training directory.', path);
end
