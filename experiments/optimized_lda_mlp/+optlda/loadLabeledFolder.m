function [images, y, subjects, info] = loadLabeledFolder(folder)
%LOADLABELEDFOLDER Read a flat folder of man_/woman_<person>_<image> images.
%   PNG-only folders use the project's loadDataset unchanged. Folders with
%   JPEG files are decoded in memory (files are never converted or moved)
%   with the same filename convention: male 0, female 1 (positive class).
%   Labels come only from filenames, never from model predictions.
folder = string(folder);
if ~isfolder(folder)
    error('optlda:InvalidDatasetPath', 'Dataset folder not found.');
end
entries = dir(fullfile(folder, '*'));
entries = entries(~[entries.isdir]);
names = string({entries.name}).';
[~, ~, extensions] = fileparts(names);
extensions = lower(extensions);
if isempty(names)
    error('optlda:EmptyDataset', 'The dataset folder is empty.');
end
if all(extensions == ".png")
    [images, y, subjects, samples] = loadDataset(folder);
    filenames = samples.Filename;
else
    supported = ismember(extensions, [".png", ".jpg", ".jpeg"]);
    if ~all(supported)
        error('optlda:UnsupportedImage', 'Only PNG and JPEG files are supported.');
    end
    [~, order] = sort(lower(names));
    filenames = names(order);
    n = numel(filenames);
    images = cell(n, 1);
    y = zeros(n, 1);
    subjects = strings(n, 1);
    for k = 1:n
        [~, stem] = fileparts(filenames(k));
        [y(k), subjects(k)] = parseImageFilename(stem + ".png");
        pixels = imread(fullfile(folder, filenames(k)));
        if ~isa(pixels, 'uint8') || ~ismember(size(pixels, 3), [1 3])
            error('optlda:UnsupportedImage', 'Image %d must be 8-bit grayscale or RGB.', k);
        end
        images{k} = pixels;
    end
end
[~, ~, formats] = fileparts(filenames);
fileHashes = string(arrayfun(@(name) finalInternal.checksum(fullfile(folder, name), true), filenames, 'UniformOutput', false));
sizes = cell2mat(cellfun(@(I) [size(I, 1), size(I, 2), size(I, 3)], images, 'UniformOutput', false));
info = struct('NumImages', numel(images), 'ClassCounts', [nnz(y == 0) nnz(y == 1)], ...
    'NumSubjects', numel(unique(subjects)), ...
    'SubjectCounts', [numel(unique(subjects(y == 0))) numel(unique(subjects(y == 1)))], ...
    'ImagesPerSubject', unique(groupcounts(subjects)).', ...
    'Formats', unique(lower(formats)).', 'ImageSizes', unique(sizes, 'rows'), ...
    'FileSHA256', fileHashes, 'Filenames', filenames, ...
    'FingerprintSHA256', finalInternal.checksum(cellstr(filenames + ":" + fileHashes), false));
end
