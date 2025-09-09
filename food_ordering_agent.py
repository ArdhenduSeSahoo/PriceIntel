from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from typing import Dict, List, TypedDict, Annotated, Optional
import json
import os
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
from dateutil import parser as date_parser
import re

@dataclass
class FoodItem:
    name: str
    price: float
    category: str
    description: str = ""

# Sample menu data
MENU_ITEMS = [
    FoodItem("Margherita Pizza", 12.99, "Pizza", "Classic pizza with tomato sauce, mozzarella, and fresh basil"),
    FoodItem("Pepperoni Pizza", 14.99, "Pizza", "Pizza with pepperoni, tomato sauce, and mozzarella cheese"),
    FoodItem("Chicken Burger", 9.99, "Burger", "Grilled chicken breast with lettuce, tomato, and mayo"),
    FoodItem("Beef Burger", 11.99, "Burger", "Juicy beef patty with cheese, lettuce, tomato, and onions"),
    FoodItem("Caesar Salad", 8.99, "Salad", "Fresh romaine lettuce with Caesar dressing, croutons, and parmesan"),
    FoodItem("Pasta Carbonara", 13.99, "Pasta", "Creamy pasta with bacon, eggs, and parmesan cheese"),
    FoodItem("Fish Tacos", 10.99, "Tacos", "Grilled fish with cabbage slaw and chipotle mayo"),
    FoodItem("Chocolate Cake", 6.99, "Dessert", "Rich chocolate cake with chocolate frosting"),
]

class AgentState(TypedDict):
    messages: List[dict]
    user_intent: str
    cart_items: List[Dict]
    session_id: str
    current_step: str
    delivery_date: Optional[str]
    delivery_time: Optional[str]

class FoodOrderingAgent:
    def __init__(self):
        # Check for OpenAI API key
        if not os.getenv("OPENAI_API_KEY"):
            self.llm = None
            print("Warning: OPENAI_API_KEY not found. Using mock responses.")
        else:
            self.llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.7)
        
        self.menu_items = {item.name.lower(): item for item in MENU_ITEMS}
        self.carts = {}  # Session-based carts
        self.workflow = self._create_workflow()
    
    def _create_workflow(self):
        workflow = StateGraph(AgentState)
        
        # Add nodes
        workflow.add_node("understand_intent", self.understand_intent)
        workflow.add_node("show_menu", self.show_menu)
        workflow.add_node("add_to_cart", self.add_to_cart)
        workflow.add_node("view_cart", self.view_cart)
        workflow.add_node("confirm_order", self.confirm_order)
        workflow.add_node("schedule_delivery", self.schedule_delivery)
        workflow.add_node("general_chat", self.general_chat)
        
        # Set entry point
        workflow.set_entry_point("understand_intent")
        
        # Add conditional edges
        workflow.add_conditional_edges(
            "understand_intent",
            self.route_intent,
            {
                "menu": "show_menu",
                "add_item": "add_to_cart",
                "view_cart": "view_cart",
                "confirm_order": "confirm_order",
                "schedule_delivery": "schedule_delivery",
                "general": "general_chat"
            }
        )
        
        # All nodes end the conversation
        workflow.add_edge("show_menu", END)
        workflow.add_edge("add_to_cart", END)
        workflow.add_edge("view_cart", END)
        workflow.add_edge("confirm_order", END)
        workflow.add_edge("schedule_delivery", END)
        workflow.add_edge("general_chat", END)
        
        return workflow.compile()
    
    def understand_intent(self, state: AgentState) -> AgentState:
        last_message = state["messages"][-1]["content"]
        
        # Simple intent classification
        message_lower = last_message.lower()
        
        if any(word in message_lower for word in ["menu", "items", "available", "what do you have"]):
            intent = "menu"
        elif any(word in message_lower for word in ["schedule", "book for", "deliver on", "tomorrow", "next week", "future", "date", "time"]):
            intent = "schedule_delivery"
        elif any(word in message_lower for word in ["add", "order", "want", "get", "buy"]):
            intent = "add_item"
        elif any(word in message_lower for word in ["cart", "basket", "what's in", "show cart"]):
            intent = "view_cart"
        elif any(word in message_lower for word in ["confirm", "place order", "checkout", "confirm order"]):
            intent = "confirm_order"
        else:
            intent = "general"
        
        state["user_intent"] = intent
        return state
    
    def route_intent(self, state: AgentState) -> str:
        return state["user_intent"]
    
    def show_menu(self, state: AgentState) -> AgentState:
        menu_text = "🍽️ **Our Menu:**\n\n"
        
        categories = {}
        for item in MENU_ITEMS:
            if item.category not in categories:
                categories[item.category] = []
            categories[item.category].append(item)
        
        for category, items in categories.items():
            menu_text += f"**{category}:**\n"
            for item in items:
                menu_text += f"• {item.name} - ${item.price:.2f}\n  {item.description}\n\n"
        
        menu_text += "Just tell me what you'd like to add to your cart! 🛒"
        
        state["messages"].append({"role": "assistant", "content": menu_text})
        return state
    
    def add_to_cart(self, state: AgentState) -> AgentState:
        last_message = state["messages"][-1]["content"].lower()
        session_id = state["session_id"]
        
        if session_id not in self.carts:
            self.carts[session_id] = {"items": [], "total": 0.0, "delivery_date": None, "delivery_time": None}
        
        # Extract item names from the message
        added_items = []
        for item_name, item in self.menu_items.items():
            if item_name in last_message or any(word in last_message for word in item_name.split()):
                # Add to cart
                cart_item = {
                    "name": item.name,
                    "price": item.price,
                    "category": item.category,
                    "quantity": 1
                }
                self.carts[session_id]["items"].append(cart_item)
                self.carts[session_id]["total"] += item.price
                added_items.append(item.name)
        
        if added_items:
            response = f"Great! I've added {', '.join(added_items)} to your cart! 🛒\n\n"
            response += f"Current total: ${self.carts[session_id]['total']:.2f}\n\n"
            response += "Would you like to add anything else, view your cart, or confirm your order?"
        else:
            response = "I couldn't find that item on our menu. Would you like to see the menu again?"
        
        state["messages"].append({"role": "assistant", "content": response})
        return state
    
    def view_cart(self, state: AgentState) -> AgentState:
        session_id = state["session_id"]
        
        if session_id not in self.carts or not self.carts[session_id]["items"]:
            response = "Your cart is empty! 🛒 Would you like to see our menu?"
        else:
            cart = self.carts[session_id]
            response = "🛒 **Your Cart:**\n\n"
            for item in cart["items"]:
                response += f"• {item['name']} - ${item['price']:.2f}\n"
            response += f"\n**Total: ${cart['total']:.2f}**\n"
            
            # Add delivery schedule if set
            if cart.get("delivery_date"):
                response += f"**Scheduled Delivery:** {cart['delivery_date']}"
                if cart.get("delivery_time"):
                    response += f" at {cart['delivery_time']}"
                response += "\n"
            
            response += "\nWould you like to add more items, schedule delivery, or confirm your order?"
        
        state["messages"].append({"role": "assistant", "content": response})
        return state
    
    def confirm_order(self, state: AgentState) -> AgentState:
        session_id = state["session_id"]
        
        if session_id not in self.carts or not self.carts[session_id]["items"]:
            response = "Your cart is empty! Please add some items before confirming your order."
        else:
            cart = self.carts[session_id]
            response = f"🎉 Order confirmed! Your total is ${cart['total']:.2f}\n\n"
            response += "**Order Summary:**\n"
            for item in cart["items"]:
                response += f"• {item['name']} - ${item['price']:.2f}\n"
            
            # Add delivery info
            if cart.get("delivery_date"):
                response += f"\n📅 **Scheduled Delivery:** {cart['delivery_date']}"
                if cart.get("delivery_time"):
                    response += f" at {cart['delivery_time']}"
                response += "\n\nYour order will be delivered as scheduled. Thank you for ordering with us!"
            else:
                response += "\nYour order will be ready in 15-20 minutes. Thank you for ordering with us!"
            
            # Clear the cart after confirming
            self.carts[session_id] = {"items": [], "total": 0.0, "delivery_date": None, "delivery_time": None}
        
        state["messages"].append({"role": "assistant", "content": response})
        return state
    
    def schedule_delivery(self, state: AgentState) -> AgentState:
        last_message = state["messages"][-1]["content"]
        session_id = state["session_id"]
        
        if session_id not in self.carts:
            self.carts[session_id] = {"items": [], "total": 0.0, "delivery_date": None, "delivery_time": None}
        
        # Extract date and time information
        parsed_date, parsed_time = self._parse_datetime_from_message(last_message)
        
        if parsed_date:
            self.carts[session_id]["delivery_date"] = parsed_date
            if parsed_time:
                self.carts[session_id]["delivery_time"] = parsed_time
                response = f"Great! I've scheduled your delivery for {parsed_date} at {parsed_time}. 📅\n\n"
            else:
                response = f"Perfect! I've scheduled your delivery for {parsed_date}. ⏰\n\n"
            
            response += "Now, what would you like to order? Would you like to see our menu or add specific items to your cart?"
        else:
            response = "I'd be happy to schedule your delivery! Please tell me when you'd like your food delivered. You can say things like:\n"
            response += "• 'Tomorrow at 7 PM'\n"
            response += "• 'December 25th at noon'\n"
            response += "• 'Next Friday at 6:30 PM'\n"
            response += "• 'January 1st'\n\n"
            response += "When would you like your order delivered?"
        
        state["messages"].append({"role": "assistant", "content": response})
        return state
    
    def _parse_datetime_from_message(self, message: str):
        """Parse date and time from natural language message"""
        try:
            # Common patterns for date/time parsing
            message_lower = message.lower()
            
            # Handle relative dates
            if "tomorrow" in message_lower:
                target_date = (datetime.now() + timedelta(days=1)).strftime("%B %d, %Y")
            elif "next week" in message_lower:
                target_date = (datetime.now() + timedelta(days=7)).strftime("%B %d, %Y")
            elif "next friday" in message_lower:
                days_ahead = 4 - datetime.now().weekday()
                if days_ahead <= 0:
                    days_ahead += 7
                target_date = (datetime.now() + timedelta(days=days_ahead)).strftime("%B %d, %Y")
            else:
                # Try to parse with dateutil
                try:
                    parsed = date_parser.parse(message, fuzzy=True)
                    target_date = parsed.strftime("%B %d, %Y")
                except:
                    return None, None
            
            # Extract time patterns
            time_patterns = [
                r'(\d{1,2}):(\d{2})\s*(am|pm)',
                r'(\d{1,2})\s*(am|pm)',
                r'at\s*(\d{1,2})',
                r'noon',
                r'midnight'
            ]
            
            target_time = None
            for pattern in time_patterns:
                match = re.search(pattern, message_lower)
                if match:
                    if pattern == r'noon':
                        target_time = "12:00 PM"
                    elif pattern == r'midnight':
                        target_time = "12:00 AM"
                    else:
                        target_time = match.group(0)
                    break
            
            return target_date, target_time
            
        except Exception as e:
            return None, None
    
    def general_chat(self, state: AgentState) -> AgentState:
        if self.llm:
            # Use OpenAI for general conversation
            system_prompt = """You are a friendly food ordering assistant. You help customers order food from a restaurant. 
            Be helpful and guide them towards ordering. Keep responses concise and friendly."""
            
            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=state["messages"][-1]["content"])
            ]
            
            response = self.llm.invoke(messages)
            response_text = response.content
        else:
            # Fallback response when OpenAI is not available
            response_text = "Hello! I'm here to help you order food. Would you like to see our menu or do you have any questions about our offerings?"
        
        state["messages"].append({"role": "assistant", "content": response_text})
        return state
    
    async def process_message(self, message: str, session_id: str = "default"):
        # Initialize cart if it doesn't exist
        if session_id not in self.carts:
            self.carts[session_id] = {"items": [], "total": 0.0, "delivery_date": None, "delivery_time": None}
        
        # Create initial state
        state = {
            "messages": [{"role": "user", "content": message}],
            "user_intent": "",
            "cart_items": self.carts[session_id]["items"],
            "session_id": session_id,
            "current_step": "start"
        }
        
        # Run the workflow
        result = self.workflow.invoke(state)
        
        # Get the assistant's response
        assistant_message = result["messages"][-1]["content"]
        
        return {
            "response": assistant_message,
            "cart_items": self.carts[session_id]["items"],
            "total_amount": self.carts[session_id]["total"],
            "delivery_date": self.carts[session_id].get("delivery_date"),
            "delivery_time": self.carts[session_id].get("delivery_time")
        }
    
    def get_cart(self, session_id: str = "default"):
        if session_id not in self.carts:
            self.carts[session_id] = {"items": [], "total": 0.0, "delivery_date": None, "delivery_time": None}
        return self.carts[session_id]
    
    def clear_cart(self, session_id: str = "default"):
        self.carts[session_id] = {"items": [], "total": 0.0, "delivery_date": None, "delivery_time": None}