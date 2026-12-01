function [stage, source] = independentProvenance(official, samples)
%INDEPENDENTPROVENANCE Format the verified evaluation scope and batch size.
stage = "Synthetic independent testing";
if official
    stage = "Official independent testing";
end
source = samples + " evaluated images | frozen final models";
end
