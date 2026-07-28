#include <mujoco/mjplugin.h>
#include <mujoco/mujoco.h>

#include <geometry_msgs/msg/wrench_stamped.hpp>
#include <rclcpp/rclcpp.hpp>

#include <array>
#include <chrono>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

namespace bxi_seated_disturbance
{

using Wrench = geometry_msgs::msg::WrenchStamped;

namespace
{

std::string plugin_string(
  const mjModel * model, int plugin_id, const char * key,
  const std::string & fallback)
{
  const char * value = mj_getPluginConfig(model, plugin_id, key);
  return value == nullptr || std::strlen(value) == 0 ? fallback : value;
}

double plugin_double(
  const mjModel * model, int plugin_id, const char * key, double fallback)
{
  const std::string value = plugin_string(model, plugin_id, key, "");
  return value.empty() ? fallback : std::stod(value);
}

struct WrenchHub
{
  rclcpp::Node::SharedPtr node;
  rclcpp::Subscription<Wrench>::SharedPtr subscription;
  std::unique_ptr<rclcpp::executors::SingleThreadedExecutor> executor;
  std::thread thread;
  std::mutex mutex;
  std::array<double, 6> wrench{};
  std::chrono::steady_clock::time_point received_at{};
  bool received = false;
};

WrenchHub * acquire_hub(const std::string & topic)
{
  // The vendor simulator tears the global ROS context down before every
  // cloned mjData is destroyed, so use process-lifetime storage as the other
  // BXI plugins do.
  static WrenchHub * hub = nullptr;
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
  hub = new WrenchHub();
  WrenchHub * const created = hub;
  rclcpp::NodeOptions options;
  options.enable_rosout(false);
  options.use_global_arguments(false);
  created->node = rclcpp::Node::make_shared(
    "mujoco_seated_disturbance", options);
  created->subscription = created->node->create_subscription<Wrench>(
    topic, rclcpp::SensorDataQoS().keep_last(1),
    [created](Wrench::ConstSharedPtr message)
    {
      const auto & value = message->wrench;
      std::lock_guard<std::mutex> guard(created->mutex);
      created->wrench = {
        value.force.x, value.force.y, value.force.z,
        value.torque.x, value.torque.y, value.torque.z};
      created->received_at = std::chrono::steady_clock::now();
      created->received = true;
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

}  // namespace

class SeatedDisturbancePlugin
{
public:
  static void register_plugin()
  {
    mjpPlugin plugin;
    mjp_defaultPlugin(&plugin);
    plugin.name = "MujocoSeatedDisturbanceRosPlugin";
    plugin.capabilityflags = mjPLUGIN_SENSOR;
    static const char * attributes[] = {
      "topic_name", "body_name", "command_timeout"};
    plugin.nattribute = 3;
    plugin.attributes = attributes;
    plugin.nstate = +[](const mjModel *, int) {return 0;};
    plugin.nsensordata = +[](const mjModel *, int, int) {return 1;};
    plugin.needstage = mjSTAGE_VEL;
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
      delete reinterpret_cast<SeatedDisturbancePlugin *>(
        data->plugin_data[plugin_id]);
      data->plugin_data[plugin_id] = 0;
    };
    plugin.reset = +[](const mjModel *, double *, void * plugin_data, int)
    {
      auto * instance = reinterpret_cast<SeatedDisturbancePlugin *>(plugin_data);
      instance->clear();
    };
    plugin.compute = +[](
      const mjModel * model, mjData * data, int plugin_id, int)
    {
      auto * instance = reinterpret_cast<SeatedDisturbancePlugin *>(
        data->plugin_data[plugin_id]);
      instance->compute(model, data);
    };
    mjp_registerPlugin(&plugin);
  }

private:
  static SeatedDisturbancePlugin * create(
    const mjModel * model, int plugin_id)
  {
    const std::string topic = plugin_string(
      model, plugin_id, "topic_name", "/elf3/seated/experiment/wrench");
    const std::string body_name = plugin_string(
      model, plugin_id, "body_name", "torso_link");
    const double timeout = plugin_double(
      model, plugin_id, "command_timeout", 0.15);
    const int body_id = mj_name2id(model, mjOBJ_BODY, body_name.c_str());
    if(topic.empty() || body_id <= 0 || timeout <= 0.0)
    {
      mju_error("[BxiSeatedDisturbance] invalid topic/body/timeout");
      return nullptr;
    }
    auto * instance = new SeatedDisturbancePlugin();
    instance->body_id_ = body_id;
    instance->timeout_ = timeout;
    instance->hub_ = acquire_hub(topic);
    return instance;
  }

  void clear()
  {
    // The next compute cycle explicitly clears this body's applied wrench.
    command_was_active_ = true;
  }

  void compute(const mjModel *, mjData * data)
  {
    mjtNum * target = data->xfrc_applied + 6 * body_id_;
    std::array<double, 6> command{};
    bool active = false;
    {
      std::lock_guard<std::mutex> guard(hub_->mutex);
      if(hub_->received)
      {
        const double age = std::chrono::duration<double>(
          std::chrono::steady_clock::now() - hub_->received_at).count();
        if(age <= timeout_)
        {
          command = hub_->wrench;
          active = true;
        }
      }
    }
    if(active)
    {
      for(int index = 0; index < 6; ++index)
      {
        target[index] = command[index];
      }
      command_was_active_ = true;
    }
    else if(command_was_active_)
    {
      // Clear our final command exactly once.  Leaving xfrc_applied untouched
      // while idle preserves MuJoCo GUI/manual perturbations in normal use.
      mju_zero(target, 6);
      command_was_active_ = false;
    }
  }

  int body_id_ = -1;
  double timeout_ = 0.15;
  WrenchHub * hub_ = nullptr;
  bool command_was_active_ = false;
};

}  // namespace bxi_seated_disturbance

mjPLUGIN_LIB_INIT
{
  bxi_seated_disturbance::SeatedDisturbancePlugin::register_plugin();
}
