function [images, y, subjectIDs, metadata, issues] = loadDataset(datasetPath)
%LOADDATASET Read a flat directory of labeled PNG images in filename order.
%   IMAGES is an N-by-1 cell array. Y and SUBJECTIDS are N-by-1 columns.
%   Each row of METADATA describes the corresponding image. Keep it local.
%   Request ISSUES to collect invalid entries and return only decoded valid rows.

if ischar(datasetPath) && isrow(datasetPath)
    datasetPath = string(datasetPath);
end
if ~isstring(datasetPath) || ~isscalar(datasetPath) || ismissing(datasetPath) ...
        || strlength(datasetPath) == 0 || ~isfolder(datasetPath)
    error('genderRecognition:InvalidDatasetPath', ...
        'The dataset path must identify an existing directory.');
end

entries = dir(fullfile(datasetPath, '*'));
entries = entries(~ismember({entries.name}, {'.', '..'}));
if isempty(entries)
    error('genderRecognition:EmptyDataset', 'The dataset directory is empty.');
end
diagnose = nargout > 4;
issues = struct('Message', {}, 'Identifier', {}, 'Image', {});
if any([entries.isdir]) && ~diagnose
    error('genderRecognition:UnexpectedSubdirectory', ...
        'The dataset directory must be flat and contain only the labeled PNGs.');
end

[~, order] = sort(lower(string({entries.name})));
entries = entries(order);
filenames = reshape(string({entries.name}), [], 1);
numImages = numel(entries);
y = zeros(numImages, 1);
subjectIDs = strings(numImages, 1);
imageIDs = strings(numImages, 1);
sampleIDs = strings(numImages, 1);
for k = 1:numImages
    try
        assert(~entries(k).isdir, 'genderRecognition:UnexpectedSubdirectory', ...
            'Unexpected subdirectory "%s". The dataset must be flat.', filenames(k));
        [y(k), subjectIDs(k), imageIDs(k), sampleIDs(k)] = parseImageFilename(filenames(k));
    catch cause
        if ~diagnose
            rethrow(cause);
        end
        issues(end + 1) = issue(cause.message, cause.identifier, entries(k)); %#ok<AGROW>
    end
end

[~, ~, groups] = unique(sampleIDs);
counts = accumarray(groups, 1);
duplicate = find(sampleIDs ~= "" & counts(groups) > 1);
if ~isempty(duplicate)
    message = compose("Filename ""%s"" resolves to a sample identifier used by multiple files.", ...
        filenames(duplicate));
    if ~diagnose
        error('genderRecognition:DuplicateSampleID', '%s', message(1));
    end
    for k = 1:numel(message)
        issues(end + 1) = issue(message(k), "genderRecognition:DuplicateSampleID", entries(duplicate(k))); %#ok<AGROW>
    end
    sampleIDs(duplicate) = "";
end

images = cell(numImages, 1);
imageSizes = zeros(numImages, 3);
pixelTypes = strings(numImages, 1);
for k = find(sampleIDs ~= "").'
    path = fullfile(entries(k).folder, entries(k).name);
    try
        [pixels, colorMap, alpha] = imread(path, 'png');
    catch cause
        failure = MException('genderRecognition:UnreadableImage', ...
            'Could not decode PNG "%s".', entries(k).name);
        if ~diagnose
            throwAsCaller(addCause(failure, cause));
        end
        issues(end + 1) = issue(failure.message, failure.identifier, entries(k)); %#ok<AGROW>
        continue
    end
    if ~isempty(colorMap) || ~isempty(alpha)
        message = sprintf('PNG "%s" must be grayscale or truecolor RGB without transparency.', entries(k).name);
        if ~diagnose
            error('genderRecognition:UnsupportedImage', '%s', message);
        end
        issues(end + 1) = issue(message, "genderRecognition:UnsupportedImage", entries(k)); %#ok<AGROW>
        continue
    end
    images{k} = pixels;
    imageSizes(k, :) = [size(pixels, 1), size(pixels, 2), size(pixels, 3)];
    pixelTypes(k) = string(class(pixels));
end

metadata = table(sampleIDs, subjectIDs, imageIDs, y, filenames, ...
    imageSizes(:, 1), imageSizes(:, 2), imageSizes(:, 3), pixelTypes, ...
    'VariableNames', {'SampleID', 'SubjectID', 'ImageID', 'Label', ...
    'Filename', 'Height', 'Width', 'Channels', 'PixelType'});
valid = ~cellfun(@isempty, images);
images = images(valid);
y = y(valid);
subjectIDs = subjectIDs(valid);
metadata = metadata(valid, :);
end

function value = issue(message, identifier, entry)
value = struct('Message', string(message), 'Identifier', string(identifier), ...
    'Image', ~entry.isdir && endsWith(entry.name, '.png', 'IgnoreCase', true));
end
