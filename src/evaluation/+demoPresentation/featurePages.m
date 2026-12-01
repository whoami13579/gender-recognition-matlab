function pages = featurePages(pca, lda, pcaMessage, ldaMessage)
%FEATUREPAGES Visualize real projection coordinates or verified model summaries.
pages = repmat(demoPresentation.page(""), 1, 0);
if ~isempty(pca)
    note = context(pca) + " | " + pca.Retained + " retained components | selection: " + ...
        pca.Options.SelectionMode;
    if pca.Options.SelectionMode == "explainedVariance"
        note = note + " at " + compose("%.1f%%", 100*pca.Options.ExplainedVarianceThreshold);
    else
        note = note + " | component setting: " + pca.Options.NumComponents;
    end
    pages(end+1) = demoPresentation.page("PCA spectrum and variance", [1 3], @(ax) drawSpectrum(ax,pca), note);
    pages(end+1) = demoPresentation.page("PCA eigenfaces", [2 2], @(ax) drawEigenfaces(ax,pca), note);
end
if isempty(pca) || isempty(pca.Coordinates)
    if pcaMessage ~= ""
        pages(end+1) = demoPresentation.page("PCA class projections", [0 0], [], pcaMessage);
    end
else
    pages(end+1) = demoPresentation.page("PCA class projections", [1 1], @(ax) drawPCA(ax,pca), context(pca));
end
if isempty(lda)
    if ldaMessage ~= ""
        pages(end+1) = demoPresentation.page("Fisher LDA class projections", [0 0], [], ldaMessage);
    end
    return
end
s = demoPresentation.style();
means = table(s.Classes.', lda.Means(:), 'VariableNames', {'Class', 'Projected mean'});
if ~isempty(lda.Variances)
    means.("Sample variance") = lda.Variances(:);
end
note = context(lda) + " | Female minus male projected mean: " + compose("%.5g", lda.Separation);
if isempty(lda.Coordinates)
    pages(end+1) = demoPresentation.page("Fisher LDA class projections", [0 0], [], [note; ldaMessage], means);
else
    pages(end+1) = demoPresentation.page("Fisher LDA class projections", [1 1], ...
        @(ax) drawLDA(ax, lda), note, means);
end
end

function note = context(data)
shape = strjoin(string(data.ImageSize), " × ");
note = data.Scope + " | " + data.NumSamples + " fitted images | preprocessing " + shape + " (H × W × C)";
if isfield(data, 'Revision')
    note = note + " | revision " + extractBefore(data.Revision, min(9, strlength(data.Revision)+1));
end
end

function drawSpectrum(ax, pca)
s = demoPresentation.style();
values = {pca.Eigenvalues, 100*pca.ExplainedVariance, 100*pca.CumulativeVariance};
labels = ["Covariance eigenvalue", "Individual variance (%)", "Cumulative variance (%)"];
for k = 1:3
    plot(ax(k), values{k}, 'Color', s.Colors(1,:), 'LineWidth', 2);
    xline(ax(k), pca.Retained, '--', 'Retained', 'LabelVerticalAlignment', 'bottom');
    xlabel(ax(k), 'Component index');
    title(ax(k), labels(k));
    grid(ax(k), 'on');
end
ylim(ax(3), [0 100]);
if pca.Options.SelectionMode == "explainedVariance"
    yline(ax(3), 100*pca.Options.ExplainedVarianceThreshold, ':', 'Target');
end
end

function drawEigenfaces(ax, pca)
for k = 1:numel(ax)
    if k > size(pca.Components,2) || prod(pca.ImageSize) ~= size(pca.Components,1)
        demoPresentation.placeholder(ax(k), "Component unavailable");
        continue
    end
    pixels = reshape(pca.Components(:,k), pca.ImageSize);
    scale = max(abs(pixels), [], 'all');
    if scale > 0
        pixels = 0.5 + 0.5 * pixels / scale;
    end
    imshow(pixels, 'Parent', ax(k), 'InitialMagnification', 'fit');
    title(ax(k), "Eigenface " + k, 'Visible', 'on');
end
end

function drawPCA(ax, pca)
[z, labels] = deal(pca.Coordinates, pca.Labels);
s = demoPresentation.style();
hold(ax, 'on');
for k = 1:2
    rows = labels == k-1;
    y = repmat(k-1, nnz(rows), 1);
    if size(z,2) > 1
        y = z(rows,2);
    end
    scatter(ax, z(rows,1), y, 35, s.Colors(k,:), s.Markers(k), 'filled', 'DisplayName', s.Classes(k));
end
xlabel(ax, 'PC 1 score');
if size(z,2) > 1
    ylabel(ax, 'PC 2 score');
else
    ylim(ax, [-0.5 1.5]);
    yticks(ax, 0:1);
    yticklabels(ax, s.Classes);
    ylabel(ax, 'Class');
end
title(ax, 'Training projection');
legend(ax, 'Location', 'best');
grid(ax, 'on');
end

function drawLDA(ax, lda)
z = lda.Coordinates;
[~, edges] = histcounts(z, 'BinMethod', 'auto');
s = demoPresentation.style();
hold(ax, 'on');
for k = 1:2
    histogram(ax, z(lda.Labels == k-1), edges, 'FaceColor', s.Colors(k,:), ...
        'FaceAlpha', 0.55, 'DisplayName', s.Classes(k));
    xline(ax, lda.Means(k), s.Lines(k+1), 'Color', s.Colors(k,:), 'LineWidth', 2, ...
        'DisplayName', s.Classes(k) + " mean");
end
xlabel(ax, 'Fisher discriminant score');
ylabel(ax, 'Images per shared bin');
title(ax, 'One-dimensional training projection');
legend(ax, 'Location', 'best');
grid(ax, 'on');
end
