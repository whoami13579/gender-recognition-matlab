function digest = pipelineStageInputs(k, m, extra)
dependencies = [];
if k == 6
    dependencies = [4 5];
elseif k == 7
    dependencies = 6;
elseif k == 8
    dependencies = 2:7;
end
digest = finalInternal.checksum(struct('Key', string(m.Key), 'Stage', k, ...
    'Paths', string({m.Stages(dependencies).Path}), 'Digests', string({m.Stages(dependencies).Digest}), ...
    'Extra', extra), false);
end
