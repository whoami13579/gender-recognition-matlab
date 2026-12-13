function [loss, gW, gb] = mlpObjective(Z, y, W, b, activation, lossName, lambda)
%MLPOBJECTIVE Data loss (BCE or MSE on the sigmoid output) and gradients.
%   LOSS excludes the L2 penalty; gradients include lambda * W (weights only).
%   BCE is in nats per sample; MSE is the mean squared probability error, so
%   their magnitudes are on different scales and must not be compared.
[logits, inputs, pre] = optlda.mlpForward(Z, W, b, activation);
n = numel(y);
switch lossName
    case "bce"
        margin = (1 - 2 * y) .* logits;
        loss = mean(max(margin, 0) + log1p(exp(-abs(margin))));
    case "mse"
        p = 1 ./ (1 + exp(-logits));
        loss = mean((p - y) .^ 2);
end
if ~isfinite(loss)
    error('optlda:NumericalRange', 'The MLP loss is not finite.');
end
if nargout < 2
    return
end
p = 1 ./ (1 + exp(-logits));
if lossName == "bce"
    delta = (p - y) / n;
else
    delta = 2 * (p - y) .* p .* (1 - p) / n;
end
L = numel(W);
gW = cell(1, L);
gb = cell(1, L);
for l = L:-1:1
    gW{l} = inputs{l}.' * delta + lambda * W{l};
    gb{l} = sum(delta, 1);
    if l > 1
        delta = (delta * W{l}.') .* derivative(pre{l - 1}, inputs{l}, activation);
    end
end
end

function d = derivative(pre, act, activation)
switch activation
    case "tanh"
        d = 1 - act .^ 2;
    case "sigmoid"
        d = act .* (1 - act);
    case "relu"
        d = double(pre > 0);
    case "leakyrelu"
        d = 0.01 + 0.99 * double(pre > 0);
end
end
