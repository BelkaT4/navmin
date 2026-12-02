"""Group alternate descriptions of one registered seed, never ordinary rivals."""
from math import hypot,sqrt


def group_window_scores(ranked,expected_area):
    kept=[];trace=[];radius=max(4.,min(12.,.25*sqrt(expected_area)))
    for item in sorted(ranked,key=lambda r:-r.total_score):
        c=item.candidate;group=c.window_group
        equivalent=None
        if c.detection_channel=='WINDOW_RECONSTRUCTION' and c.window_geometry_ratio is not None and group is not None:
            for representative in kept:
                old=representative.candidate
                if old.detection_channel!='WINDOW_RECONSTRUCTION' or old.window_group!=group:continue
                a,b=c.bbox,old.bbox
                overlap=max(0,min(a.x2,b.x2)-max(a.x,b.x))*max(0,min(a.y2,b.y2)-max(a.y,b.y))
                if (overlap>=.8*min(a.width*a.height,b.width*b.height)
                        and hypot(c.center_x-old.center_x,c.center_y-old.center_y)<=radius):
                    equivalent=old;break
        if equivalent is None:kept.append(item)
        else:trace.append(dict(reason='SAME_REGISTERED_SEED_VIEW',kept=equivalent.candidate_id,removed=c.candidate_id,group=group))
    return kept,trace
