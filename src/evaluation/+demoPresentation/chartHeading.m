function chartHeading(layout, heading, note)
%CHARTHEADING Place report-ready provenance inside an exported chart layout.
title(layout, heading, 'FontSize', 17, 'Interpreter', 'none');
lines = splitlines(join(string(note(:)), newline));
lines = strip(lines);
lines = lines(strlength(lines) > 0);
if ~isempty(lines)
    % Bound the line length so captions fit on detached report figures.
    wrapped = regexp(cellstr(lines), '.{1,96}(?:\s+|$)|\S+', 'match');
    lines = strip(string([wrapped{:}]));
    subtitle(layout, cellstr(lines(:)), 'FontSize', 12, 'Interpreter', 'none');
end
end
