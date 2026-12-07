function [stage, source] = independentProvenance(official, samples, retrospective)
%INDEPENDENTPROVENANCE Format the verified evaluation scope and batch size.
arguments
    official (1,1) logical
    samples
    retrospective (1,1) logical = false
end
stage = "Synthetic independent testing";
if retrospective
    stage = "Retrospective held-out validation";
elseif official
    stage = "Official independent testing";
end
source = samples + " evaluated images | frozen final models";
end
