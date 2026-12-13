function X = preprocess(images, prep)
%PREPROCESS Deterministic per-image transforms to an N-by-D feature matrix.
%   Every operation depends on one image only, so no statistics are fitted
%   and the result for an image never depends on other images. With the
%   original options the output equals the project's transformImages.
%   PREP fields: ImageSize [H W], CropFraction (0,1], Photometric
%   ("none"|"zscore"|"histeq"|"clahe"|"tantriggs"), Mask ("none"|"ellipse").
if ~iscell(images) || isempty(images)
    error('optlda:InvalidImageBatch', 'Expected a nonempty cell array of images.');
end
images = images(:);
f = prep.CropFraction;
if ~(isnumeric(f) && isscalar(f) && f > 0 && f <= 1)
    error('optlda:InvalidConfig', 'CropFraction must be in (0, 1].');
end
if f < 1
    images = cellfun(@(I) centralCrop(I, f), images, 'UniformOutput', false);
end
base = struct('Grayscale', true, 'ImageSize', prep.ImageSize, ...
    'OutputType', "double", 'IntensityScaling', "unit");
% fitPreprocessor has no fitted parameters; it validates sizes and types.
preprocessor = fitPreprocessor(images, base);
X = transformImages(preprocessor, images);
height = prep.ImageSize(1);
width = prep.ImageSize(2);
switch string(prep.Photometric)
    case "none"
    case "zscore"
        X = zscoreRows(X);
    case "histeq"
        for k = 1:size(X, 1)
            X(k, :) = histogramEqualize(X(k, :));
        end
    case "clahe"
        for k = 1:size(X, 1)
            X(k, :) = reshape(clahe(reshape(X(k, :), height, width)), 1, []);
        end
    case "tantriggs"
        for k = 1:size(X, 1)
            X(k, :) = reshape(tanTriggs(reshape(X(k, :), height, width)), 1, []);
        end
    otherwise
        error('optlda:InvalidConfig', 'Unknown Photometric option "%s".', prep.Photometric);
end
switch string(prep.Mask)
    case "none"
    case "ellipse"
        X(:, ~ellipseMask(height, width)) = 0;
    otherwise
        error('optlda:InvalidConfig', 'Unknown Mask option "%s".', prep.Mask);
end
if any(~isfinite(X), 'all')
    error('optlda:NumericalRange', 'Preprocessing produced non-finite values.');
end
end

function I = centralCrop(I, fraction)
[h, w, ~] = size(I);
ch = max(1, round(h * fraction));
cw = max(1, round(w * fraction));
r0 = floor((h - ch) / 2) + 1;
c0 = floor((w - cw) / 2) + 1;
I = I(r0:r0 + ch - 1, c0:c0 + cw - 1, :);
end

function X = zscoreRows(X)
mu = mean(X, 2);
sigma = std(X, 0, 2);
sigma(sigma <= eps) = 1;
X = (X - mu) ./ sigma;
end

function y = histogramEqualize(x)
% Global 256-bin equalization mapped back to [0, 1].
bins = min(floor(x * 256), 255) + 1;
counts = accumarray(bins(:), 1, [256 1]);
cdf = cumsum(counts) / numel(x);
cdfMin = cdf(find(counts, 1));
if cdfMin >= 1
    y = zeros(size(x));
    return
end
y = (cdf(bins) - cdfMin) / (1 - cdfMin);
y = reshape(max(y, 0), size(x));
end

function J = clahe(I)
% Contrast-limited adaptive equalization on a 4-by-4 tile grid with 256
% bins and a clip limit of 2x the uniform bin height (OpenCV convention),
% using bilinear interpolation between tile mappings.
grid = [4 4];
numBins = 256;
clipFactor = 2;
[h, w] = size(I);
rowEdges = round(linspace(0, h, grid(1) + 1));
colEdges = round(linspace(0, w, grid(2) + 1));
bins = min(floor(I * numBins), numBins - 1) + 1;
maps = zeros(numBins, grid(1), grid(2));
for r = 1:grid(1)
    for c = 1:grid(2)
        tile = bins(rowEdges(r) + 1:rowEdges(r + 1), colEdges(c) + 1:colEdges(c + 1));
        counts = accumarray(tile(:), 1, [numBins 1]);
        limit = max(1, clipFactor * numel(tile) / numBins);
        excess = sum(max(counts - limit, 0));
        counts = min(counts, limit) + excess / numBins;
        maps(:, r, c) = cumsum(counts) / sum(counts);
    end
end
rowCenters = (rowEdges(1:end-1) + rowEdges(2:end) + 1) / 2;
colCenters = (colEdges(1:end-1) + colEdges(2:end) + 1) / 2;
[r0, r1, wr] = neighbours((1:h).', rowCenters);
[c0, c1, wc] = neighbours(1:w, colCenters);
J = zeros(h, w);
for i = 1:h
    for j = 1:w
        b = bins(i, j);
        top = (1 - wc(j)) * maps(b, r0(i), c0(j)) + wc(j) * maps(b, r0(i), c1(j));
        bottom = (1 - wc(j)) * maps(b, r1(i), c0(j)) + wc(j) * maps(b, r1(i), c1(j));
        J(i, j) = (1 - wr(i)) * top + wr(i) * bottom;
    end
end
end

function [lo, hi, weight] = neighbours(positions, centers)
positions = positions(:);
centers = centers(:);
n = numel(centers);
lo = zeros(size(positions));
for k = 1:numel(positions)
    lo(k) = max([1, find(centers <= positions(k), 1, 'last')]);
end
hi = min(lo + 1, n);
span = centers(hi) - centers(lo);
weight = zeros(size(positions));
inside = span > 0;
weight(inside) = (positions(inside) - centers(lo(inside))) ./ span(inside);
weight = min(max(weight, 0), 1);
end

function J = tanTriggs(I)
% Tan & Triggs (2010): gamma 0.2, DoG (sigma 1 and 2), two-stage contrast
% equalization (alpha 0.1, tau 10) and tanh compression.
gammaValue = 0.2;
alpha = 0.1;
tau = 10;
J = I .^ gammaValue;
J = gaussianBlur(J, 1) - gaussianBlur(J, 2);
J = J / mean(abs(J(:)) .^ alpha) ^ (1 / alpha);
J = J / mean(min(tau, abs(J(:))) .^ alpha) ^ (1 / alpha);
J = tau * tanh(J / tau);
end

function B = gaussianBlur(I, sigma)
radius = ceil(3 * sigma);
x = -radius:radius;
kernel = exp(-x .^ 2 / (2 * sigma ^ 2));
kernel = kernel / sum(kernel);
padded = I([ones(1, radius), 1:end, end * ones(1, radius)], ...
    [ones(1, radius), 1:end, end * ones(1, radius)]);
B = conv2(kernel, kernel, padded, 'valid');
end

function mask = ellipseMask(h, w)
% A fixed central ellipse (95% of the height, 80% of the width).
[cols, rows] = meshgrid(((1:w) - (w + 1) / 2) / (0.4 * w), ((1:h) - (h + 1) / 2) / (0.475 * h));
mask = reshape(rows .^ 2 + cols .^ 2 <= 1, 1, []);
end
