#include <mujoco/mjplugin.h>
#include <mujoco/mujoco.h>

#include <rclcpp/rclcpp.hpp>
#include <bxi_seated_interfaces/msg/arm_target_preview.hpp>

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace bxi_target_preview
{

using Preview = bxi_seated_interfaces::msg::ArmTargetPreview;

namespace
{

std::string plugin_string(
  const mjModel * model, int plugin_id, const char * key,
  const std::string & fallback)
{
  const char * value = mj_getPluginConfig(model, plugin_id, key);
  return value == nullptr || std::strlen(value) == 0 ? fallback : value;
}

struct PreviewHub
{
  rclcpp::Node::SharedPtr node;
  rclcpp::Subscription<Preview>::SharedPtr subscription;
  std::unique_ptr<rclcpp::executors::SingleThreadedExecutor> executor;
  std::thread thread;
  std::mutex mutex;
  Preview latest;
  bool received = false;
  std::atomic<std::uint64_t> revision{0};
};

PreviewHub * acquire_hub(const std::string & topic)
{
  // Intentionally process-lifetime storage: the vendor simulator can shut
  // down ROS before MuJoCo destroys plugin data clones.
  static PreviewHub * hub = nullptr;
  static std::mutex create_mutex;
  std::lock_guard<std::mutex> create_guard(create_mutex);
  if(hub != nullptr)
  {
    return hub;
  }
  if(!rclcpp::ok())
  {
    int argc = 0;
    char ** argv = nullptr;
    rclcpp::init(argc, argv);
  }
  hub = new PreviewHub();
  PreviewHub * const created = hub;
  rclcpp::NodeOptions options;
  options.enable_rosout(false);
  options.use_global_arguments(false);
  created->node = rclcpp::Node::make_shared("mujoco_target_preview", options);
  auto qos = rclcpp::QoS(rclcpp::KeepLast(1)).reliable().transient_local();
  created->subscription = created->node->create_subscription<Preview>(
    topic, qos,
    [created](Preview::ConstSharedPtr message)
    {
      std::lock_guard<std::mutex> guard(created->mutex);
      created->latest = *message;
      created->received = true;
      created->revision.fetch_add(1, std::memory_order_release);
    });
  created->executor =
    std::make_unique<rclcpp::executors::SingleThreadedExecutor>();
  created->executor->add_node(created->node);
  created->thread = std::thread(
    [created]()
    {
      try
      {
        created->executor->spin();
      }
      catch(const std::exception &)
      {
        // Process teardown is owned by the vendor simulator.
      }
    });
  created->thread.detach();
  return created;
}

} // namespace

class TargetPreviewPlugin
{
public:
  static void register_plugin()
  {
    mjpPlugin plugin;
    mjp_defaultPlugin(&plugin);
    plugin.name = "MujocoTargetPreviewRosPlugin";
    plugin.capabilityflags = mjPLUGIN_SENSOR;
    static const char * attributes[] = {"topic_name", "torso_body"};
    plugin.nattribute = 2;
    plugin.attributes = attributes;
    plugin.nstate = +[](const mjModel *, int) {return 0;};
    plugin.nsensordata = +[](const mjModel *, int, int) {return 1;};
    plugin.needstage = mjSTAGE_POS;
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
      delete reinterpret_cast<TargetPreviewPlugin *>(data->plugin_data[plugin_id]);
      data->plugin_data[plugin_id] = 0;
    };
    plugin.reset = +[](const mjModel *, double *, void *, int) {};
    plugin.compute = +[](
      const mjModel * model, mjData * data, int plugin_id, int)
    {
      auto * instance = reinterpret_cast<TargetPreviewPlugin *>(
        data->plugin_data[plugin_id]);
      instance->compute(model, data);
    };
    mjp_registerPlugin(&plugin);
  }

private:
  static TargetPreviewPlugin * create(const mjModel * model, int plugin_id)
  {
    const std::string topic = plugin_string(
      model, plugin_id, "topic_name", "/elf3/seated/target_preview");
    const std::string torso_name = plugin_string(
      model, plugin_id, "torso_body", "torso_link");
    const int torso_id = mj_name2id(model, mjOBJ_BODY, torso_name.c_str());
    if(torso_id < 0)
    {
      mju_error("[BxiTargetPreview] torso body not found");
      return nullptr;
    }
    auto * instance = new TargetPreviewPlugin();
    instance->torso_id_ = torso_id;
    instance->hub_ = acquire_hub(topic);
    const std::array<std::string, 3> states = {"valid", "invalid", "executing"};
    for(int side = 0; side < 2; ++side)
    {
      const std::string side_name = side == 0 ? "left" : "right";
      for(int state = 0; state < 3; ++state)
      {
        const std::string name =
          "target_preview_" + side_name + "_" + states[state];
        const int body_id = mj_name2id(model, mjOBJ_BODY, name.c_str());
        if(body_id < 0 || model->body_mocapid[body_id] < 0)
        {
          delete instance;
          mju_error("[BxiTargetPreview] target mocap body is missing");
          return nullptr;
        }
        instance->mocap_ids_[side][state] = model->body_mocapid[body_id];
        const int first_geom = model->body_geomadr[body_id];
        const int geom_count = model->body_geomnum[body_id];
        for(int offset = 0; offset < geom_count; ++offset)
        {
          instance->geom_ids_[side][state].push_back(first_geom + offset);
        }
      }
    }
    return instance;
  }

  void compute(const mjModel * model, mjData * data)
  {
    const std::uint64_t published_revision =
      hub_->revision.load(std::memory_order_acquire);
    if(published_revision != last_revision_)
    {
      std::lock_guard<std::mutex> guard(hub_->mutex);
      cached_received_ = hub_->received;
      if(cached_received_)
      {
        cached_preview_ = hub_->latest;
      }
      last_revision_ = hub_->revision.load(std::memory_order_relaxed);
      update_visibility(model, data);
    }

    if(!cached_received_ || cached_preview_.status == Preview::HIDDEN)
    {
      return;
    }
    const int state = preview_state(cached_preview_);
    if(cached_preview_.left_visible)
    {
      update_pose(data, 0, state, cached_preview_.left_pose);
    }
    if(cached_preview_.right_visible)
    {
      update_pose(data, 1, state, cached_preview_.right_pose);
    }
  }

  static int preview_state(const Preview & preview)
  {
    if(preview.status == Preview::INVALID)
    {
      return 1;
    }
    if(preview.status == Preview::EXECUTING ||
       preview.status == Preview::REACHED)
    {
      return 2;
    }
    return 0;
  }

  void update_visibility(const mjModel * model, mjData * data) const
  {
    hide_all(model, data);
    if(!cached_received_ || cached_preview_.status == Preview::HIDDEN)
    {
      return;
    }
    const int state = preview_state(cached_preview_);
    auto * rgba = const_cast<float *>(model->geom_rgba);
    for(int side = 0; side < 2; ++side)
    {
      const bool visible = side == 0 ? cached_preview_.left_visible :
        cached_preview_.right_visible;
      if(!visible)
      {
        continue;
      }
      for(const int geom_id : geom_ids_[side][state])
      {
        rgba[4 * geom_id + 3] = 1.0F;
      }
    }
  }

  void hide_all(const mjModel * model, mjData * data) const
  {
    auto * rgba = const_cast<float *>(model->geom_rgba);
    for(int side_index = 0; side_index < 2; ++side_index)
    {
      for(int state_index = 0; state_index < 3; ++state_index)
      {
        const int mocap_id = mocap_ids_[side_index][state_index];
        mjtNum * position = data->mocap_pos + 3 * mocap_id;
        position[0] = 0.0;
        position[1] = 0.0;
        position[2] = 0.0;
        mjtNum * quaternion = data->mocap_quat + 4 * mocap_id;
        quaternion[0] = 1.0;
        quaternion[1] = quaternion[2] = quaternion[3] = 0.0;
        for(const int geom_id : geom_ids_[side_index][state_index])
        {
          rgba[4 * geom_id + 3] = 0.0F;
        }
      }
    }
  }

  void update_pose(
    mjData * data, int side, int state,
    const geometry_msgs::msg::Pose & pose) const
  {
    const int mocap_id = mocap_ids_[side][state];
    const mjtNum local_position[3] = {
      pose.position.x, pose.position.y, pose.position.z};
    const mjtNum local_quaternion[4] = {
      pose.orientation.w, pose.orientation.x,
      pose.orientation.y, pose.orientation.z};
    const mjtNum * torso_position = data->xpos + 3 * torso_id_;
    const mjtNum * torso_quaternion = data->xquat + 4 * torso_id_;
    mjtNum rotated[3];
    mju_rotVecQuat(rotated, local_position, torso_quaternion);
    mjtNum * world_position = data->mocap_pos + 3 * mocap_id;
    mju_add3(world_position, torso_position, rotated);
    mjtNum * world_quaternion = data->mocap_quat + 4 * mocap_id;
    mju_mulQuat(world_quaternion, torso_quaternion, local_quaternion);
    mju_normalize4(world_quaternion);
  }

  int torso_id_ = -1;
  std::array<std::array<int, 3>, 2> mocap_ids_{{{{-1, -1, -1}}, {{-1, -1, -1}}}};
  std::array<std::array<std::vector<int>, 3>, 2> geom_ids_;
  PreviewHub * hub_ = nullptr;
  Preview cached_preview_;
  bool cached_received_ = false;
  std::uint64_t last_revision_ = 0;
};

} // namespace bxi_target_preview

mjPLUGIN_LIB_INIT
{
  bxi_target_preview::TargetPreviewPlugin::register_plugin();
}
