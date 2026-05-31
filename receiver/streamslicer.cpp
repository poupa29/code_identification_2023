#include </usr/share/dv/module.hpp>
#include <dv-sdk/processing/core.hpp>

class MyModule : public dv::ModuleBase {
private:
    dv::EventStreamSlicer slicer;

public:
    static const char *initDescription() {
        return "Slicing demo";
    }

    static void initInputs(dv::InputDefinitionList &in) {
        in.addEventInput("events");
    }

    static void initConfigOptions(dv::RuntimeConfig &configuration) {}

    void doEvery100ms(const dv::EventStore& data) {
        // Gets executed on every 100ms of event data
        // with the event data in `data`
    }

    void doEvery100Events(consy dv::EventStore& data) {
        // Gets executed every 100 events
        // with the events in `data`
    }

    MyModule() {
        // assign jobs to slicer
        slicer.doEveryTimeInterval(100000, [this](const EventStore& data){
            doEvery100ms(data);
        });

        slicer.doEveryNumberOfEvents(100, [this](const EventStore& data){
            doEvery100Events(data);
        });
    }

    void run() override {
        slicer.accept(inputs.getEventInput("events").events());
    }
}

registerModuleClass(MyModule);