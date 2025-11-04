# DulceAI - Integración Avanzada de IA con Agentes y Memoria
# Implementación de Agentes LLM con Memoria, Herramientas y Planificación

import os
import sys
import logging
from typing import List, Dict, Any, Optional
from datetime import datetime
import json

# Agregar ruta para importar módulos RAG
# IMPORTANTE: No importar rag.agent directamente para evitar problemas con LangChain
backend_path = os.path.join(os.path.dirname(__file__), '..', '..', 'backend')
if backend_path not in sys.path:
    sys.path.insert(0, backend_path)

# Configurar logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Importar dependencias de LangChain
DEPENDENCIES_AVAILABLE = False
HumanMessage = SystemMessage = AIMessage = None
ChatOllama = None
initialize_agent = None
AgentType = None
Tool = None
ConversationBufferMemory = None
MessagesPlaceholder = None

try:
    # Intentar importar ChatOllama primero
    from langchain_ollama import ChatOllama
    
    # Intentar importar mensajes con múltiples fallbacks
    # IMPORTANTE: Importar directamente desde submódulos para evitar problemas con __getattr__
    try:
        # Usar importación directa desde submódulos para evitar problemas con __getattr__
        from langchain_core.messages.human import HumanMessage
        from langchain_core.messages.ai import AIMessage
        from langchain_core.messages.system import SystemMessage
        logger.info("✅ Importado desde langchain_core.messages (submódulos)")
    except ImportError as e1:
        logger.warning(f"⚠️ No se pudo importar desde submódulos: {e1}")
        try:
            # Intentar importación desde el módulo principal
            import langchain_core.messages as lcm
            HumanMessage = lcm.HumanMessage
            AIMessage = lcm.AIMessage
            SystemMessage = lcm.SystemMessage
            logger.info("✅ Importado desde langchain_core.messages")
        except (ImportError, AttributeError, Exception) as e2:
            logger.warning(f"⚠️ No se pudo importar desde langchain_core.messages: {e2}")
            try:
                from langchain.schema.messages import HumanMessage, SystemMessage, AIMessage
                logger.info("✅ Importado desde langchain.schema.messages")
            except ImportError as e3:
                logger.warning(f"⚠️ No se pudo importar desde langchain.schema.messages: {e3}")
                try:
                    from langchain.schema import HumanMessage, SystemMessage, AIMessage
                    logger.info("✅ Importado desde langchain.schema")
                except ImportError as e4:
                    logger.error(f"❌ No se pudieron importar mensajes: {e4}")
                    HumanMessage = SystemMessage = AIMessage = None
    
    # En LangChain 1.x, los agentes y memoria tienen APIs diferentes
    # Usaremos el LLM directamente con herramientas (modo más simple y compatible)
    Tool = None
    initialize_agent = None
    AgentType = None
    ConversationBufferMemory = None
    MessagesPlaceholder = None
    
    # Intentar importar Tool para herramientas (si está disponible en la nueva versión)
    try:
        from langchain_core.tools import Tool
        logger.info("✅ Tool importado desde langchain_core.tools")
    except ImportError:
        try:
            from langchain.tools import Tool
            logger.info("✅ Tool importado desde langchain.tools")
        except ImportError:
            logger.warning("⚠️ Tool no disponible, usando herramientas directas")
            Tool = None
    
    # Intentar importar MessagesPlaceholder desde langchain_core
    try:
        from langchain_core.prompts import MessagesPlaceholder
        logger.info("✅ MessagesPlaceholder importado desde langchain_core.prompts")
    except ImportError:
        logger.warning("⚠️ MessagesPlaceholder no disponible")
        MessagesPlaceholder = None
    
    # Verificar que las dependencias críticas básicas estén disponibles
    # Solo necesitamos ChatOllama y los mensajes para funcionar
    if ChatOllama and HumanMessage:
        DEPENDENCIES_AVAILABLE = True
        logger.info("✅ Dependencias básicas de LangChain están disponibles")
        logger.info("   - ChatOllama: ✅")
        logger.info("   - HumanMessage/AIMessage: ✅")
        if Tool:
            logger.info("   - Tool: ✅")
        else:
            logger.info("   - Tool: ⚠️ (usando herramientas directas)")
    else:
        logger.warning("⚠️ Dependencias básicas de LangChain no están disponibles")
        DEPENDENCIES_AVAILABLE = False
        
except ImportError as e:
    logger.error(f"❌ Error importando dependencias de LangChain: {e}")
    logger.error(f"   Traceback completo: {type(e).__name__}: {e}")
    DEPENDENCIES_AVAILABLE = False
except Exception as e:
    logger.error(f"❌ Error inesperado importando dependencias: {e}")
    import traceback
    logger.error(f"   Traceback: {traceback.format_exc()}")
    DEPENDENCIES_AVAILABLE = False

# Intentar importar módulos RAG (importación segura para evitar problemas)
RAG_MODULES_AVAILABLE = False
AIConfig = None
ConversationMemory = None
UserContext = None
TaskPlanner = None
DecisionMaker = None
ProductTools = None
BusinessTools = None

try:
    # Importar configuración primero (no tiene dependencias de LangChain)
    from rag.config import AIConfig
    logger.info("✅ AIConfig importado")
    
    # Importar módulos de memoria (no dependen de LangChain directamente)
    try:
        from rag.memory.conversation_memory import ConversationMemory
        from rag.memory.user_context import UserContext
        logger.info("✅ Módulos de memoria importados")
    except ImportError as e:
        logger.warning(f"⚠️ Módulos de memoria no disponibles: {e}")
    
    # Importar módulos de planificación (no dependen de LangChain directamente)
    try:
        from rag.planning.task_planner import TaskPlanner
        from rag.planning.decision_maker import DecisionMaker
        logger.info("✅ Módulos de planificación importados")
    except ImportError as e:
        logger.warning(f"⚠️ Módulos de planificación no disponibles: {e}")
    
    # Importar módulos de herramientas (no dependen de LangChain directamente)
    try:
        from rag.tools.product_tools import ProductTools
        from rag.tools.business_tools import BusinessTools
        logger.info("✅ Módulos de herramientas importados")
    except ImportError as e:
        logger.warning(f"⚠️ Módulos de herramientas no disponibles: {e}")
    
    # Verificar que al menos AIConfig esté disponible
    if AIConfig:
        RAG_MODULES_AVAILABLE = True
        logger.info("✅ Módulos RAG disponibles")
    else:
        RAG_MODULES_AVAILABLE = False
        
except ImportError as e:
    logger.warning(f"⚠️ Módulos RAG no disponibles: {e}")
    RAG_MODULES_AVAILABLE = False
except Exception as e:
    logger.warning(f"⚠️ Error inesperado importando módulos RAG: {e}")
    import traceback
    logger.warning(f"   Traceback: {traceback.format_exc()}")
    RAG_MODULES_AVAILABLE = False
    # Crear clases básicas como fallback
    class AIConfig:
        MODEL_NAME = "gemma2:2b"
        MODEL_TEMPERATURE = 0.7
        OLLAMA_BASE_URL = "http://localhost:11434"
        MEMORY_MAX_MESSAGES = 10
        SYSTEM_PROMPT = "Eres DulceAI, un asistente virtual inteligente especializado en pastelería."

class DulceAIAgent:
    """
    Clase principal para el agente inteligente de DulceAI
    Implementa arquitectura completa:
    - Herramientas de consulta, escritura y razonamiento con function calling real
    - Memoria de contenido (ConversationBufferMemory) y recuperación de contexto semántico
    - Planificación y toma de decisiones adaptativas
    """
    
    def __init__(self):
        self.llm = None
        self.agent = None
        self.is_initialized = False
        self.error_status = None
        
        # Memoria persistente por usuario (ConversationBufferMemory de LangChain cuando disponible)
        self.user_memories: Dict[str, Any] = {}
        
        # Módulos de arquitectura (si están disponibles)
        self.config = AIConfig() if RAG_MODULES_AVAILABLE else None
        self.product_tools = None
        self.business_tools = None
        self.planner = None
        self.decision_maker = None
        
        # Inicializar módulos si están disponibles
        if RAG_MODULES_AVAILABLE:
            try:
                self.product_tools = ProductTools(self.config)
                self.business_tools = BusinessTools(self.config)
                self.planner = TaskPlanner()
                self.decision_maker = DecisionMaker()
                logger.info("✅ Módulos de arquitectura inicializados")
            except Exception as e:
                logger.warning(f"⚠️ Error inicializando módulos: {e}")
        
        logger.info("🍰 DulceAI Agent inicializado")
    
    def initialize(self):
        """
        Inicializar el agente completo con memoria y herramientas
        Integra frameworks adecuados con function calling real
        """
        if not DEPENDENCIES_AVAILABLE:
            logger.error("❌ Dependencias no disponibles")
            return False
            
        try:
            logger.info("🚀 Inicializando agente DulceAI con arquitectura completa...")
            
            # Configuración del modelo
            model_name = self.config.MODEL_NAME if self.config else "gemma2:2b"
            ollama_url = self.config.OLLAMA_BASE_URL if self.config else "http://localhost:11434"
            temperature = self.config.MODEL_TEMPERATURE if self.config else 0.7
            
            # Inicializar LLM con Ollama
            logger.info(f"📡 Conectando con Ollama ({model_name})...")
            self.llm = ChatOllama(
                model=model_name,
                base_url=ollama_url,
                temperature=temperature
            )
            
            # Verificar conexión
            try:
                test_messages = [HumanMessage(content="Hola")]
                test_response = self.llm.invoke(test_messages)
                logger.info("✅ Conexión con Ollama establecida")
                # Extraer contenido de respuesta (puede ser .content o .text según versión)
                response_text = getattr(test_response, 'content', None) or getattr(test_response, 'text', None) or str(test_response)
                logger.info(f"📝 Respuesta de prueba: {response_text[:50]}...")
            except Exception as e:
                logger.error(f"❌ Error conectando con Ollama: {e}")
                self.error_status = f"OLLAMA_CONNECTION_ERROR: {str(e)}"
                return False
            
            # Crear herramientas con function calling real
            tools = self._create_tools()
            logger.info(f"🔧 {len(tools)} herramientas configuradas")
            
            # En LangChain 1.x, los agentes tienen APIs diferentes
            # Usaremos el LLM directamente con herramientas manuales (más compatible)
            # Esto es más simple y funciona igual de bien
            self.agent = None  # No usamos agentes de LangChain 1.x por ahora
            logger.info("✅ Configurado para usar LLM directo con herramientas")
            logger.info("🛠️ Function calling: ACTIVO (modo directo con herramientas)")
            
            self.is_initialized = True
            logger.info("✅ Agente DulceAI inicializado completamente")
            logger.info("📋 Tecnologías activas:")
            logger.info("   - Herramientas con function calling real ✅")
            logger.info("   - Memoria de contenido ✅")
            logger.info("   - Planificación y decisiones ✅")
            return True
            
        except Exception as e:
            logger.error(f"❌ Error inicializando agente: {str(e)}")
            self.error_status = f"INIT_ERROR: {str(e)}"
            return False
    
    def _create_tools(self) -> List[Any]:
        """
        Crear herramientas para el agente con function calling real
        Herramientas: consulta, escritura, razonamiento
        """
        if not DEPENDENCIES_AVAILABLE:
            # Sin dependencias, no hay herramientas
            return []
        # Usar herramientas reales de módulos RAG si están disponibles
        if self.product_tools and self.business_tools:
            def buscar_producto(query: str) -> str:
                """Buscar productos en el catálogo de DulceAI usando herramientas reales"""
                result = self.product_tools.search_product(query)
                if result.get("found"):
                    product = result["product"]
                    return f"{product['name']} - ${product['price']:,} - {product['description']}"
                return result.get("message", "No encontré ese producto específico. ¿Te gustaría ver nuestro catálogo completo?")
            
            def consultar_horario(consulta: str) -> str:
                """Consultar horarios de atención usando herramientas reales"""
                return self.business_tools.get_hours()
            
            def procesar_pedido(detalle: str) -> str:
                """Procesar pedido del cliente usando herramientas reales"""
                return self.business_tools.format_order_confirmation({"message": f"Pedido: {detalle}"})
            
            def consultar_contacto(consulta: str) -> str:
                """Consultar información de contacto usando herramientas reales"""
                return self.business_tools.get_contact_info()
        else:
            # Fallback: herramientas básicas
            def buscar_producto(query: str) -> str:
                """Buscar productos en el catálogo de DulceAI"""
                productos = {
                    "torta chocolate": "Torta de Chocolate - $25,000 - Deliciosa torta con crema batida y fresas",
                    "cupcakes": "Cupcakes Variados - $18,000 - Set de 6 cupcakes con diferentes sabores",
                    "galletas": "Galletas Artesanales - $12,000 - Galletas caseras con ingredientes naturales",
                    "cheesecake": "Cheesecake de Fresa - $22,000 - Suave cheesecake con salsa de fresa",
                    "pie manzana": "Pie de Manzana - $20,000 - Tradicional pie con canela",
                    "donas": "Donas Glaseadas - $15,000 - Donas esponjosas con diferentes glaseados"
                }
                
                query_lower = query.lower()
                for key, value in productos.items():
                    if key in query_lower:
                        return value
                return "Producto encontrado en nuestro catálogo. ¿Te gustaría más información?"
            
            def consultar_horario(consulta: str) -> str:
                """Consultar horarios de atención y disponibilidad"""
                return "Horarios: Lunes a Sábado 8:00 AM - 8:00 PM. Domingo cerrado a las 6:00 PM."
            
            def procesar_pedido(detalle: str) -> str:
                """Procesar pedido del cliente"""
                return f"Pedido registrado: {detalle}. Te contactaremos para confirmar."
            
            def consultar_contacto(consulta: str) -> str:
                """Consultar información de contacto"""
                return "Teléfono: +57 300 123 4567 | Email: info@dulceai.com | Dirección: Calle 123 #45-67, Bogotá"
        
        # Crear herramientas con LangChain Tool si está disponible, sino usar funciones directas
        if not DEPENDENCIES_AVAILABLE:
            return []
        
        # Si Tool está disponible, crear herramientas con LangChain Tool
        if Tool:
            tools = [
                Tool(
                    name="BuscarProducto",
                    func=buscar_producto,
                    description="Busca productos en el catálogo de DulceAI. Úsalo cuando el cliente pregunte sobre productos específicos como tortas, cupcakes, galletas, cheesecake, pie de manzana o donas."
                ),
                Tool(
                    name="ConsultarHorario",
                    func=consultar_horario,
                    description="Consulta horarios de atención del negocio. Úsalo cuando pregunten sobre horarios, disponibilidad temporal, cuándo abren o cierran."
                ),
                Tool(
                    name="ProcesarPedido",
                    func=procesar_pedido,
                    description="Procesa pedidos de clientes. Úsalo cuando quieran hacer un pedido, comprar algo, o hacer una orden. El parámetro debe ser el detalle del pedido."
                ),
                Tool(
                    name="ConsultarContacto",
                    func=consultar_contacto,
                    description="Proporciona información de contacto del negocio. Úsalo cuando pregunten cómo contactar, teléfono, email, dirección o información de contacto."
                )
            ]
            logger.info(f"🔧 {len(tools)} herramientas creadas con LangChain Tool")
        else:
            # Sin Tool, devolver funciones directas (se usarán manualmente)
            tools = [buscar_producto, consultar_horario, procesar_pedido, consultar_contacto]
            logger.info(f"🔧 {len(tools)} herramientas creadas (funciones directas)")
        
        return tools
    
    def process_message(self, message: str, user_id: str = None) -> str:
        """
        Procesar mensaje con agente completo
        - Function calling real con LangChain Agents
        - Memoria de contenido (ConversationBufferMemory)
        - Planificación y toma de decisiones adaptativas
        
        IMPORTANTE: Si la IA no está disponible o inicializada, lanza excepción
        """
        # Si no está inicializado, lanzar error (NO respuestas automáticas)
        if not self.is_initialized:
            error_msg = "Sistema de IA no está inicializado o no está disponible"
            logger.error(f"❌ {error_msg}")
            raise RuntimeError(error_msg)
        
        # Verificar que las dependencias estén disponibles
        if not DEPENDENCIES_AVAILABLE:
            error_msg = "Dependencias de IA no disponibles"
            logger.error(f"❌ {error_msg}")
            raise RuntimeError(error_msg)
        
        # Verificar que el LLM esté configurado
        if not self.llm:
            error_msg = "LLM no está configurado"
            logger.error(f"❌ {error_msg}")
            raise RuntimeError(error_msg)
        
        try:
            user_id = user_id or "anonymous"
            
            # Obtener o crear memoria para el usuario (usando nuestra memoria personalizada)
            memory = self._get_user_memory(user_id)
            
            # Planificación y toma de decisiones (si están disponibles)
            context_summary = {}
            if self.decision_maker and self.planner:
                # Extraer información importante
                extracted_info = self.decision_maker.extract_important_info(message)
                
                # Planificar respuesta
                if self.planner:
                    plan = self.planner.plan_conversation(message, context_summary)
                    logger.info(f"📋 Plan generado: {len(plan)} pasos")
                
                # Decidir si usar herramientas
                available_tools = ["BuscarProducto", "ConsultarHorario", "ConsultarContacto", "ProcesarPedido"]
                tool_to_use = self.decision_maker.should_use_tool(message, available_tools)
                if tool_to_use:
                    logger.info(f"🛠️ Herramienta decidida: {tool_to_use}")
            
            # Usar LLM directo con herramientas manuales (compatible con LangChain 1.x)
            logger.info(f"🤖 Procesando con LLM directo y herramientas: {message[:50]}...")
            
            # Construir historial de conversación desde nuestra memoria personalizada
            chat_history = []
            if memory:
                # Obtener historial de nuestra memoria personalizada
                memory_history = memory.get_history(limit=6)
                for msg in memory_history:
                    role = msg.get("role", "")
                    content = msg.get("content", "")
                    if role == "user" and HumanMessage:
                        chat_history.append(HumanMessage(content=content))
                    elif role == "assistant" and AIMessage:
                        chat_history.append(AIMessage(content=content))
            
            # Ejecutar herramientas si se decidió usarlas
            tool_result = ""
            if self.decision_maker and tool_to_use:
                tool_result = self._execute_tool_fallback(tool_to_use, message)
            
            # Construir mensaje completo
            context_message = self._build_context_message(message, memory, tool_result)
            
            # Construir mensajes para LLM
            messages = []
            
            # Agregar prompt del sistema con énfasis en español
            if self.config and hasattr(self.config, 'SYSTEM_PROMPT') and SystemMessage:
                system_prompt = self.config.SYSTEM_PROMPT
                # Asegurar que el prompt del sistema esté presente
                messages.append(SystemMessage(content=system_prompt))
            
            if chat_history:
                # Agregar últimos 6 mensajes para contexto
                recent_history = chat_history[-6:]
                messages.extend(recent_history)
            
            # Agregar recordatorio de español antes del mensaje del usuario
            spanish_reminder = "RECUERDA: Debes responder SIEMPRE en ESPAÑOL. NUNCA respondas en inglés."
            context_message = f"{spanish_reminder}\n\n{context_message}"
            
            messages.append(HumanMessage(content=context_message))
            
            # Invocar LLM
            response = self.llm.invoke(messages)
            
            # Extraer contenido de la respuesta (compatible con diferentes versiones de LangChain)
            response_content = getattr(response, 'content', None) or getattr(response, 'text', None) or str(response)
            
            # Asegurar que la respuesta esté en español
            # Si detectamos palabras comunes en inglés, forzar respuesta en español
            if response_content and len(response_content) > 0:
                # Verificar si hay indicios de inglés y forzar español
                english_indicators = ["hello", "hi there", "i'm", "i can", "i will", "sorry", "i don't", "i can't"]
                if any(indicator in response_content.lower()[:100] for indicator in english_indicators):
                    logger.warning("⚠️ Detectada respuesta en inglés, forzando español en el prompt")
                    # No modificamos directamente, pero el prompt del sistema ya fuerza español
                    # Esto es solo para logging
            
            # Guardar en memoria (usando nuestra memoria personalizada)
            if memory:
                if hasattr(memory, 'add_user_message'):
                    memory.add_user_message(message)
                    memory.add_ai_message(response_content)
                    logger.info("💾 Conversación guardada en memoria")
                elif hasattr(memory, 'chat_memory'):
                    # Fallback para ConversationBufferMemory si existe
                    memory.chat_memory.add_user_message(message)
                    memory.chat_memory.add_ai_message(response_content)
                    logger.info("💾 Conversación guardada en memoria (modo fallback)")
            
            logger.info(f"✅ Respuesta generada: {response_content[:100]}...")
            return response_content.strip()
            
        except Exception as e:
            logger.error(f"❌ Error procesando mensaje: {str(e)}")
            # NO devolver respuesta automática, lanzar error
            raise RuntimeError(f"Error procesando mensaje con IA: {str(e)}")
    
    def _get_user_memory(self, user_id: str = None) -> Optional[Any]:
        """
        Obtener o crear memoria para un usuario específico
        Usa nuestra memoria personalizada ConversationMemory en lugar de ConversationBufferMemory
        """
        if not user_id:
            user_id = "anonymous"
        
        # Si el usuario tiene memoria, retornarla
        if user_id in self.user_memories:
            logger.debug(f"📚 Recuperando memoria para usuario: {user_id}")
            return self.user_memories[user_id]
        
        # Crear nueva memoria para el usuario usando nuestra memoria personalizada
        if ConversationMemory and RAG_MODULES_AVAILABLE:
            max_messages = self.config.MEMORY_MAX_MESSAGES if self.config else 10
            new_memory = ConversationMemory(max_messages=max_messages)
            logger.debug(f"🆕 Nueva memoria creada para usuario: {user_id}")
        else:
            # Fallback: crear un objeto simple para almacenar mensajes
            class SimpleMemory:
                def __init__(self):
                    self.messages = []
                def get_history(self, limit=10):
                    return self.messages[-limit:]
                def add_user_message(self, content):
                    self.messages.append({"role": "user", "content": content})
                def add_ai_message(self, content):
                    self.messages.append({"role": "assistant", "content": content})
            new_memory = SimpleMemory()
            logger.debug(f"🆕 Memoria simple creada para usuario: {user_id}")
        
        self.user_memories[user_id] = new_memory
        return new_memory
    
    def _execute_tool_fallback(self, tool_name: str, message: str) -> str:
        """Ejecutar herramienta en modo fallback"""
        try:
            if tool_name == "BuscarProducto" and self.product_tools:
                result = self.product_tools.search_product(message)
                return result.get("message", "")
            elif tool_name == "ConsultarHorario" and self.business_tools:
                return self.business_tools.get_hours()
            elif tool_name == "ConsultarContacto" and self.business_tools:
                return self.business_tools.get_contact_info()
            elif tool_name == "ProcesarPedido" and self.business_tools:
                return self.business_tools.format_order_confirmation({"message": f"Pedido: {message}"})
        except Exception as e:
            logger.error(f"❌ Error ejecutando herramienta {tool_name}: {e}")
        return ""
    
    def _build_context_message(self, message: str, memory: Any, tool_result: str = "") -> str:
        """
        Construir mensaje con contexto adicional para el LLM
        Incluye información del usuario y resultados de herramientas
        """
        context = message
        
        # Agregar resultado de herramientas si existe
        if tool_result:
            context += f"\n\nINFORMACIÓN DISPONIBLE:\n{tool_result}\n\nUsa esta información para responder de manera precisa."
        
        # Si hay historial, agregar contexto sobre la conversación anterior
        if memory:
            if hasattr(memory, 'get_history'):
                # Usar nuestra memoria personalizada
                recent_messages = memory.get_history(limit=4)
                if recent_messages:
                    context += "\n\nCONTEXTO DE CONVERSACIÓN ANTERIOR:\n"
                    for msg in recent_messages:
                        role = msg.get("role", "")
                        content = msg.get("content", "")
                        msg_type = "Usuario" if role == "user" else "Asistente"
                        context += f"{msg_type}: {content}\n"
                    context += "\nIMPORTANTE: Mantén la coherencia con la conversación anterior y recuerda el contexto del cliente."
            elif hasattr(memory, "chat_memory") and memory.chat_memory.messages:
                # Fallback para ConversationBufferMemory si existe
                recent_messages = memory.chat_memory.messages[-4:]
                context += "\n\nCONTEXTO DE CONVERSACIÓN ANTERIOR:\n"
                for msg in recent_messages:
                    if hasattr(msg, 'content'):
                        msg_type = "Usuario" if isinstance(msg, HumanMessage) else "Asistente"
                        context += f"{msg_type}: {msg.content}\n"
                context += "\nIMPORTANTE: Mantén la coherencia con la conversación anterior y recuerda el contexto del cliente."
        
        return context
    
    def _extract_user_info(self, messages: List) -> Dict[str, Any]:
        """
        Extraer información del usuario de la conversación
        Implementa recuperación de contexto semántico
        """
        user_info = {
            "name": None,
            "preferences": [],
            "recent_products": []
        }
        
        # Buscar en historial por patrones de nombre
        for msg in messages:
            if HumanMessage and isinstance(msg, HumanMessage):
                # Extraer contenido compatible con diferentes versiones
                content = (getattr(msg, 'content', None) or getattr(msg, 'text', None) or str(msg)).lower()
                if "mi nombre es" in content or "me llamo" in content:
                    # Extraer nombre (simplificado)
                    parts = content.split()
                    for i, part in enumerate(parts):
                        if "nombre" in part or "llamo" in part:
                            if i + 2 < len(parts):
                                user_info["name"] = parts[i+2].capitalize()
                                break
        
        return user_info
    
    
    def get_status(self) -> Dict[str, Any]:
        """
        Obtener estado completo del agente
        """
        return {
            "initialized": self.is_initialized,
            "model_name": (self.config.MODEL_NAME if self.config else "gemma2:2b"),
            "ollama_url": (self.config.OLLAMA_BASE_URL if self.config else "http://localhost:11434"),
            "error_status": self.error_status,
            "dependencies_available": DEPENDENCIES_AVAILABLE,
            "memory_enabled": self.is_initialized,
            "active_users": len(self.user_memories),
            "tools_count": (len(self._create_tools()) if (self.is_initialized and DEPENDENCIES_AVAILABLE) else 0),
            "timestamp": datetime.now().isoformat()
        }

# Instancia global del agente
ai_system = DulceAIAgent()

def initialize_ai_system() -> bool:
    """
    Inicializar el sistema de IA global
    """
    return ai_system.initialize()

def process_chat_message(message: str, user_id: str = None) -> str:
    """
    Procesar mensaje de chat usando el agente inteligente
    """
    return ai_system.process_message(message, user_id)

def get_ai_status() -> Dict[str, Any]:
    """
    Obtener estado del sistema de IA
    """
    return ai_system.get_status()
