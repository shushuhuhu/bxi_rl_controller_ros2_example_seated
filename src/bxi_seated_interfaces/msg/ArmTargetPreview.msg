uint8 HIDDEN=0
uint8 VALID=1
uint8 INVALID=2
uint8 EXECUTING=3
uint8 REACHED=4

std_msgs/Header header
uint64 plan_id
uint8 status
bool left_visible
geometry_msgs/Pose left_pose
bool right_visible
geometry_msgs/Pose right_pose
string reason
