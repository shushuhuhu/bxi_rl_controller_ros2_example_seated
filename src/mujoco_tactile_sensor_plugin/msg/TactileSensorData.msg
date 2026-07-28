std_msgs/Header header

# Normal force measured by every tactile cell.
float64[] forces

# Cell positions and normal directions in header.frame_id.
geometry_msgs/Point[] positions
geometry_msgs/Vector3[] normals

uint8 SURFACE_PLANE=1
uint8 SURFACE_CYLINDER=2
uint8 surface_type

uint8 GRID_SQUARE=1
uint8 GRID_HEX=2
uint8 grid_type

float64 sensor_interval
