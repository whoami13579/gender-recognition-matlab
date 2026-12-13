function audit = auditDatasets(folders, names)
%AUDITDATASETS Integrity, duplicate and near-duplicate checks across folders.
%   Exact duplicates compare SHA-256 of decoded pixels (format independent).
%   Near-duplicates compare 32-by-32 grayscale, per-image standardized
%   thumbnails by Pearson correlation (>= 0.98 flagged, >= 0.95 counted).
%   Subject IDs are dataset-local numbers, so equal ID strings in two
%   folders do not establish that the same person appears in both.
arguments
    folders (1, :) string
    names (1, :) string
end
thumbPrep = struct('ImageSize', [32 32], 'CropFraction', 1, 'Photometric', "zscore", 'Mask', "none");
sets = struct('Name', {}, 'Info', {}, 'PixelSHA256', {}, 'Thumbs', {}, 'Subjects', {}, 'Labels', {});
for k = 1:numel(folders)
    if ~isfolder(folders(k))
        sets(end + 1) = struct('Name', names(k), 'Info', struct('Available', false), ... %#ok<AGROW>
            'PixelSHA256', strings(0, 1), 'Thumbs', [], 'Subjects', strings(0, 1), 'Labels', []);
        continue
    end
    [images, y, subjects, info] = optlda.loadLabeledFolder(folders(k));
    info.Available = true;
    pixelHashes = string(cellfun(@pixelHash, images, 'UniformOutput', false));
    info.WithinExactDuplicatePairs = numel(pixelHashes) - numel(unique(pixelHashes));
    thumbs = optlda.preprocess(images, thumbPrep);
    R = corrMatrix(thumbs, thumbs);
    R(logical(eye(size(R)))) = -Inf;
    upper = triu(true(size(R)), 1);
    info.WithinNearDuplicatePairs098 = nnz(R(upper) >= 0.98);
    info.WithinNearDuplicatePairs095 = nnz(R(upper) >= 0.95);
    sets(end + 1) = struct('Name', names(k), 'Info', info, 'PixelSHA256', pixelHashes, ... %#ok<AGROW>
        'Thumbs', thumbs, 'Subjects', subjects, 'Labels', y);
end
pairs = struct('A', {}, 'B', {}, 'ExactDuplicates', {}, 'NearDuplicates098', {}, ...
    'NearDuplicates095', {}, 'MaxCorrelation', {}, 'SharedSubjectIDStrings', {}, ...
    'LabelAgreementOfNearDuplicates', {});
for a = 1:numel(sets)
    for b = a + 1:numel(sets)
        if isempty(sets(a).Thumbs) || isempty(sets(b).Thumbs)
            continue
        end
        R = corrMatrix(sets(a).Thumbs, sets(b).Thumbs);
        [ia, ib] = find(R >= 0.98);
        agreement = NaN;
        if ~isempty(ia)
            agreement = mean(sets(a).Labels(ia) == sets(b).Labels(ib));
        end
        pairs(end + 1) = struct('A', sets(a).Name, 'B', sets(b).Name, ... %#ok<AGROW>
            'ExactDuplicates', numel(intersect(sets(a).PixelSHA256, sets(b).PixelSHA256)), ...
            'NearDuplicates098', numel(ia), 'NearDuplicates095', nnz(R >= 0.95), ...
            'MaxCorrelation', max(R, [], 'all'), ...
            'SharedSubjectIDStrings', numel(intersect(sets(a).Subjects, sets(b).Subjects)), ...
            'LabelAgreementOfNearDuplicates', agreement);
    end
end
audit = struct('Datasets', rmfield(sets, {'Thumbs', 'PixelSHA256', 'Subjects', 'Labels'}), 'Pairs', pairs, ...
    'Method', "Decoded-pixel SHA-256 for exact duplicates; Pearson correlation of 32x32 standardized grayscale thumbnails for near-duplicates.");
end

function h = pixelHash(I)
digest = java.security.MessageDigest.getInstance('SHA-256');
header = sprintf('%d %d %d %s\n', size(I, 1), size(I, 2), size(I, 3), class(I));
digest.update(typecast(unicode2native(header, 'UTF-8'), 'int8'));
pixels = I(:);
if islogical(pixels)
    pixels = uint8(pixels);
end
digest.update(typecast(pixels, 'int8'));
h = lower(string(reshape(dec2hex(typecast(digest.digest(), 'uint8'), 2).', 1, [])));
end

function R = corrMatrix(A, B)
A = (A - mean(A, 2)) ./ max(std(A, 0, 2), eps);
B = (B - mean(B, 2)) ./ max(std(B, 0, 2), eps);
R = (A * B.') / (size(A, 2) - 1);
end
