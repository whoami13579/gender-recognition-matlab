function logits = mlpLogits(model, Z)
%MLPLOGITS Female-class logits; ensembles average member logits.
if model.Implementation == "project-fitMLP"
    [~, logits] = predictMLP(model.Members{1}, Z);
    return
end
Zs = (Z - model.Mean) / model.Scale;
logits = zeros(size(Zs, 1), 1);
for m = 1:numel(model.Members)
    member = model.Members{m};
    logits = logits + optlda.mlpForward(Zs, member.Weights, member.Biases, model.Options.Activation);
end
logits = logits / numel(model.Members);
end
