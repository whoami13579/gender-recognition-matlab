function [images, index, report, samples, issues] = loadImages(path)
% Aggregate integrity and a private, filename-free exact-content index.
if nargout > 4
    [images, labels, subjects, samples, issues] = loadDataset(path);
else
    [images, labels, subjects, samples] = loadDataset(path);
end
[fingerprint, hashes] = fingerprintDecodedDataset(images, samples);
index = struct('Hashes', hashes, 'Labels', labels, 'Subjects', subjects);
[~, first, groups] = unique(subjects);
counts = accumarray(groups, 1);
pairs = 0;
crossSubject = 0;
conflicts = 0;
if ~isempty(hashes)
    [~, ~, hashGroups] = unique(hashes);
    pairs = countPairs(accumarray(hashGroups, 1));
    crossSubject = pairs - countPairs(accumarray(findgroups(hashes, subjects), 1));
    conflicts = pairs - countPairs(accumarray(findgroups(hashes, labels), 1));
end
report = struct('NumImages', numel(images), 'ClassCounts', [nnz(labels == 0) nnz(labels == 1)], ...
    'ClassProportions', [nnz(labels == 0) nnz(labels == 1)] / max(1,numel(images)), ...
    'ImagesPerSubject', counts, 'UniqueSampleCount', height(samples), 'SubjectCounts', [nnz(labels(first) == 0) nnz(labels(first) == 1)], ...
    'ImagesPerSubjectValues', unique(counts).', 'ImageShapes', ...
    unique([samples.Height samples.Width samples.Channels], 'rows'), ...
    'PixelTypes', unique(samples.PixelType).', 'DecodedSHA256', fingerprint, ...
    'DuplicateSamplePairs', pairs, 'DuplicateCrossSubjectPairs', crossSubject, ...
    'ConflictingLabelPairs', conflicts);
end

function pairs = countPairs(counts)
pairs = sum(counts .* (counts - 1)) / 2;
end
