#include <mujoco/mjplugin.h>
#include <mujoco/mujoco.h>

#include <rclcpp/rclcpp.hpp>

#include <mujoco_tactile_sensor_plugin/msg/tactile_sensor_data.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace bxi_tactile
{

using TactileSensorData =
  mujoco_tactile_sensor_plugin::msg::TactileSensorData;

namespace
{

void rotate_transpose(
  mjtNum result[3], const mjtNum matrix[9], const mjtNum vector[3])
{
  mjtNum temporary[3];
  mju_mulMatTVec3(temporary, matrix, vector);
  mju_copy3(result, temporary);
}

std::vector<int> parse_ints(const char * text)
{
  std::vector<int> values;
  if(text == nullptr)
  {
    return values;
  }
  char * end = nullptr;
  while(*text != '\0')
  {
    const long value = std::strtol(text, &end, 10);
    if(end == text)
    {
      ++text;
      continue;
    }
    values.push_back(static_cast<int>(value));
    text = end;
  }
  return values;
}

double parse_double(
  const mjModel * model, int plugin_id, const char * key,
  double default_value, bool required = false)
{
  const char * text = mj_getPluginConfig(model, plugin_id, key);
  if(text == nullptr || std::strlen(text) == 0)
  {
    if(required)
    {
      mju_error("[BxiTactileSensor] required plugin attribute is missing");
    }
    return default_value;
  }
  return std::strtod(text, nullptr);
}

std::string parse_string(
  const mjModel * model, int plugin_id, const char * key,
  const std::string & default_value = {})
{
  const char * text = mj_getPluginConfig(model, plugin_id, key);
  if(text == nullptr || std::strlen(text) == 0)
  {
    return default_value;
  }
  return text;
}

using TactilePublisher = rclcpp::Publisher<TactileSensorData>;

struct PublisherHub
{
  rclcpp::Node::SharedPtr node;
  std::unordered_map<std::string, TactilePublisher::SharedPtr> publishers;
  std::mutex mutex;
};

std::pair<rclcpp::Node *, TactilePublisher *> acquire_publisher(
  const std::string & topic)
{
  // This hub intentionally lives until process exit.  The vendor simulator
  // shuts the global ROS context down before MuJoCo destroys every mjData
  // clone; avoiding late rclcpp object destruction prevents a teardown race.
  static PublisherHub * hub = new PublisherHub();
  std::lock_guard<std::mutex> guard(hub->mutex);
  if(hub->node == nullptr)
  {
    rclcpp::NodeOptions options;
    options.enable_rosout(false);
    options.use_global_arguments(false);
    hub->node = rclcpp::Node::make_shared(
      "mujoco_tactile_sensors", options);
  }
  auto & publisher = hub->publishers[topic];
  if(publisher == nullptr)
  {
    publisher = hub->node->create_publisher<TactileSensorData>(
      topic, rclcpp::SensorDataQoS().keep_last(1));
  }
  return {hub->node.get(), publisher.get()};
}

} // namespace

class TactileSensorPlugin
{
public:
  static void register_plugin()
  {
    mjpPlugin plugin;
    mjp_defaultPlugin(&plugin);
    plugin.name = "MujocoTactileSensorRosPlugin";
    plugin.capabilityflags = mjPLUGIN_SENSOR;

    static const char * attributes[] = {
      "sensor_nums", "sensor_interval", "surface_radius", "is_hex_grid",
      "frame_id", "topic_name", "publish_rate", "contact_margin",
      "force_sign"};
    plugin.nattribute = sizeof(attributes) / sizeof(attributes[0]);
    plugin.attributes = attributes;

    plugin.nstate = +[](const mjModel *, int) {return 0;};
    plugin.nsensordata = +[](const mjModel * model, int plugin_id, int)
    {
      const auto counts = parse_ints(
        mj_getPluginConfig(model, plugin_id, "sensor_nums"));
      if(counts.size() != 2 || counts[0] <= 0 || counts[1] <= 0)
      {
        mju_error("[BxiTactileSensor] sensor_nums must contain two positive integers");
        return 0;
      }
      return counts[0] * counts[1];
    };
    plugin.needstage = mjSTAGE_ACC;
    plugin.init = +[](const mjModel * model, mjData * data, int plugin_id)
    {
      auto * instance = create(model, plugin_id);
      if(instance == nullptr)
      {
        return -1;
      }
      data->plugin_data[plugin_id] = reinterpret_cast<uintptr_t>(instance);
      return 0;
    };
    plugin.destroy = +[](mjData * data, int plugin_id)
    {
      delete reinterpret_cast<TactileSensorPlugin *>(data->plugin_data[plugin_id]);
      data->plugin_data[plugin_id] = 0;
    };
    plugin.reset = +[](const mjModel *, double *, void * plugin_data, int)
    {
      auto * instance = reinterpret_cast<TactileSensorPlugin *>(plugin_data);
      instance->simulation_count_ = 0;
    };
    plugin.compute = +[](
      const mjModel * model, mjData * data, int plugin_id, int)
    {
      auto * instance = reinterpret_cast<TactileSensorPlugin *>(
        data->plugin_data[plugin_id]);
      instance->compute(model, data);
    };
    mjp_registerPlugin(&plugin);
  }

private:
  static TactileSensorPlugin * create(const mjModel * model, int plugin_id)
  {
    const auto counts = parse_ints(
      mj_getPluginConfig(model, plugin_id, "sensor_nums"));
    if(counts.size() != 2 || counts[0] <= 0 || counts[1] <= 0)
    {
      mju_error("[BxiTactileSensor] sensor_nums must contain two positive integers");
      return nullptr;
    }
    const double interval = parse_double(
      model, plugin_id, "sensor_interval", 0.0, true);
    const double surface_radius = parse_double(
      model, plugin_id, "surface_radius", 0.0);
    const std::string grid = parse_string(
      model, plugin_id, "is_hex_grid", "false");
    const std::string topic = parse_string(model, plugin_id, "topic_name");
    const std::string frame = parse_string(model, plugin_id, "frame_id");
    const double publish_rate = parse_double(
      model, plugin_id, "publish_rate", 100.0);
    const double contact_margin = parse_double(
      model, plugin_id, "contact_margin", 0.005);
    const double force_sign = parse_double(
      model, plugin_id, "force_sign", 1.0);
    if(interval <= 0.0 || publish_rate <= 0.0 || contact_margin < 0.0 ||
       surface_radius != 0.0 || grid != "false" || topic.empty())
    {
      mju_error(
        "[BxiTactileSensor] invalid plane-grid plugin configuration");
      return nullptr;
    }

    int sensor_id = -1;
    for(int index = 0; index < static_cast<int>(model->nsensor); ++index)
    {
      if(model->sensor_type[index] == mjSENS_PLUGIN &&
         model->sensor_plugin[index] == plugin_id)
      {
        sensor_id = index;
        break;
      }
    }
    if(sensor_id < 0 || model->sensor_objtype[sensor_id] != mjOBJ_SITE)
    {
      mju_error("[BxiTactileSensor] plugin must be attached to a site");
      return nullptr;
    }

    return new TactileSensorPlugin(
      model, sensor_id, counts[0], counts[1], interval, frame, topic,
      publish_rate, contact_margin, force_sign);
  }

  TactileSensorPlugin(
    const mjModel * model, int sensor_id, int count_x, int count_y,
    double interval, const std::string & configured_frame,
    const std::string & topic, double publish_rate, double contact_margin,
    double force_sign)
  : sensor_id_(sensor_id), site_id_(model->sensor_objid[sensor_id]),
    count_x_(count_x), count_y_(count_y), interval_(interval),
    half_extent_x_(0.5 * count_x * interval + contact_margin),
    half_extent_y_(0.5 * count_y * interval + contact_margin),
    contact_margin_(contact_margin),
    force_sign_(force_sign >= 0.0 ? 1.0 : -1.0), topic_(topic)
  {
    frame_id_ = configured_frame;
    if(frame_id_.empty())
    {
      const char * name = mj_id2name(model, mjOBJ_SITE, site_id_);
      frame_id_ = name == nullptr ? "tactile_patch" : name;
    }

    positions_.resize(static_cast<std::size_t>(count_x_ * count_y_ * 3));
    for(int x_index = 0; x_index < count_x_; ++x_index)
    {
      for(int y_index = 0; y_index < count_y_; ++y_index)
      {
        const int index = x_index * count_y_ + y_index;
        positions_[3 * index] =
          (x_index - 0.5 * (count_x_ - 1)) * interval_;
        positions_[3 * index + 1] =
          (y_index - 0.5 * (count_y_ - 1)) * interval_;
        positions_[3 * index + 2] = 0.0;
      }
    }

    publish_skip_ = std::max(
      static_cast<int>(std::lround(1.0 / (publish_rate * model->opt.timestep))),
      1);
    if(!rclcpp::ok())
    {
      int argc = 0;
      char ** argv = nullptr;
      rclcpp::init(argc, argv);
    }
    const auto handles = acquire_publisher(topic_);
    node_ = handles.first;
    publisher_ = handles.second;

    const int cell_count = count_x_ * count_y_;
    message_.header.frame_id = frame_id_;
    message_.surface_type = TactileSensorData::SURFACE_PLANE;
    message_.grid_type = TactileSensorData::GRID_SQUARE;
    message_.sensor_interval = interval_;
    message_.forces.resize(cell_count);
    message_.positions.resize(cell_count);
    message_.normals.resize(cell_count);
    for(int index = 0; index < cell_count; ++index)
    {
      message_.positions[index].x = positions_[3 * index];
      message_.positions[index].y = positions_[3 * index + 1];
      message_.positions[index].z = positions_[3 * index + 2];
      message_.normals[index].x = 0.0;
      message_.normals[index].y = 0.0;
      message_.normals[index].z = 1.0;
    }
  }

  void compute(const mjModel * model, mjData * data)
  {
    // The tactile data is consumed through ROS at publish_rate.  Scanning all
    // contacts at MuJoCo's 500 Hz physics rate only repeats work and stalls the
    // simulator/GUI thread, so sample contacts only on publish cycles.
    ++simulation_count_;
    if(simulation_count_ % publish_skip_ != 0)
    {
      return;
    }

    auto * sensor_data = data->sensordata + model->sensor_adr[sensor_id_];
    const int cell_count = count_x_ * count_y_;
    mju_zero(sensor_data, cell_count);

    const int site_body = model->site_bodyid[site_id_];
    const int site_weld = model->body_weldid[site_body];
    const mjtNum * site_position = data->site_xpos + 3 * site_id_;
    const mjtNum * site_matrix = data->site_xmat + 9 * site_id_;

    for(int contact_index = 0; contact_index < data->ncon; ++contact_index)
    {
      const auto & contact = data->contact[contact_index];
      const int body1 = model->geom_bodyid[contact.geom1];
      const int body2 = model->geom_bodyid[contact.geom2];
      const bool site_is_body1 = model->body_weldid[body1] == site_weld;
      const bool site_is_body2 = model->body_weldid[body2] == site_weld;
      if(site_is_body1 == site_is_body2)
      {
        continue;
      }

      mjtNum relative_world[3];
      mjtNum relative_site[3];
      mju_sub3(relative_world, contact.pos, site_position);
      rotate_transpose(relative_site, site_matrix, relative_world);
      if(std::abs(relative_site[0]) > half_extent_x_ ||
         std::abs(relative_site[1]) > half_extent_y_ ||
         std::abs(relative_site[2]) > contact_margin_)
      {
        continue;
      }

      const int x_index = std::clamp(
        static_cast<int>(std::lround(
          relative_site[0] / interval_ + 0.5 * (count_x_ - 1))),
        0, count_x_ - 1);
      const int y_index = std::clamp(
        static_cast<int>(std::lround(
          relative_site[1] / interval_ + 0.5 * (count_y_ - 1))),
        0, count_y_ - 1);
      const int cell_index = x_index * count_y_ + y_index;

      mjtNum contact_force[6] = {};
      mj_contactForce(model, data, contact_index, contact_force);
      // MuJoCo reports the unilateral normal magnitude in contact_force[0].
      // Publishing that scalar avoids a geom-order-dependent sign ambiguity;
      // tangential forces are deliberately outside this first-stage interface.
      sensor_data[cell_index] += std::max(
        0.0, static_cast<double>(force_sign_ * std::abs(contact_force[0])));
    }

    publish(sensor_data, cell_count);
  }

  void publish(const mjtNum * forces, int cell_count)
  {
    if(!rclcpp::ok() || node_ == nullptr || publisher_ == nullptr)
    {
      return;
    }
    message_.header.stamp = node_->get_clock()->now();
    for(int index = 0; index < cell_count; ++index)
    {
      message_.forces[index] = forces[index];
    }
    publisher_->publish(message_);
  }

  int sensor_id_ = -1;
  int site_id_ = -1;
  int count_x_ = 0;
  int count_y_ = 0;
  double interval_ = 0.0;
  double half_extent_x_ = 0.0;
  double half_extent_y_ = 0.0;
  double contact_margin_ = 0.0;
  double force_sign_ = 1.0;
  std::string frame_id_;
  std::string topic_;
  std::vector<double> positions_;
  TactileSensorData message_;
  int publish_skip_ = 1;
  std::uint64_t simulation_count_ = 0;
  rclcpp::Node * node_ = nullptr;
  TactilePublisher * publisher_ = nullptr;
};

} // namespace bxi_tactile

mjPLUGIN_LIB_INIT
{
  bxi_tactile::TactileSensorPlugin::register_plugin();
}
