function [idx] = find_time_match_id(time,t)
%% Used to find the index of matched time point
% Xiong Xiao, 03/29/2023 @Shanghai

%%
idx = nan(size(t));
time_bin = mean(diff(time));
for k=1:length(t)
    if t(k)>=time(1)-time_bin &&  t(k)<=time(end)+time_bin
        [~,idx0]=min(abs(time-t(k)));
        idx(k) = idx0(1);
    end
end

end