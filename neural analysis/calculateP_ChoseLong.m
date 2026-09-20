function P_ChoseLong = calculateP_ChoseLong(cue_type, CueInterval, Choices)
%% Function to calculate Percentage_ChoseLong
% Xiong Xiao, 04/16/2025 @Shanghai
%
% e.g., P_ChoseLong_temp = calculateP_ChoseLong(CueInterval_type, CueInterval, Choices);
%
%%
P_ChoseLong = nan(1,length(cue_type));

for k = 1:length(cue_type)
    cue_temp = Choices(CueInterval==cue_type(k));
    if ~isempty(cue_temp) && ~all(isnan(cue_temp))
        P_ChoseLong(k) = mean(cue_temp(~isnan(cue_temp)) == 2,'omitnan');
    end
end

end
